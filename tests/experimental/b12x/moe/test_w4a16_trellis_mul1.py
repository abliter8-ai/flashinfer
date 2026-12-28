"""CPU contracts and GPU independent-reference parity tests for EXL3 MUL1."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from b12x.gemm import trellis_linear
from b12x.gemm.trellis_linear._preparation import _lut_memory
from b12x.gemm.trellis_linear._tuning import (
    TUNING as TRELLIS_LINEAR_TUNING,
    TrellisQuery,
)
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.w4a16.exl3 import (
    prepare_exl3_moe_weights,
    read_exl3_layer,
    read_exl3_manifest,
)
from b12x.moe._shared.kernels.w4a16.exl3_synth import (
    Exl3SynthConfig,
    write_exl3_checkpoint,
)
from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config
from b12x.moe._shared.kernels.w4a16.kernel import execution as w4a16_execution
from b12x.moe._shared.kernels.w4a16.kernel import fused_launch as w4a16_fused_launch
from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    compile_mixed_trellis3,
)
from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
from b12x.moe._shared.kernels.w4a16.prepare import (
    _trellis256_marker_codebook,
    prepare_trellis256_moe_weights,
)
from b12x.moe._shared.trellis_codebooks import (
    CODEBOOKS,
    CODEBOOK_SENTINELS,
    LUT_E4M3,
    LUT_FP16,
    MCG,
    MCG_MULTIPLIER,
    MUL1,
    MUL1_MULTIPLIER,
    PROCEDURAL_NPK,
    codebook_requires_lut,
    normalize_codebook,
    normalize_w4a8_arm_codebook,
    validate_codebook_bits,
)
from b12x.moe.checkpoints.exl3 import trellis_from_exl3
from b12x.moe.fused_moe import (
    ActivationMode,
    ActivationSpec,
    MoEGeometry,
    TrellisConfig,
    TrellisSource,
)
from b12x.moe.fused_moe.config import TrellisCodebook
from b12x.preparation import DeviceIdentity, PreparedCall, PreparationSession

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


def _decode_mul1_fp16_numpy(states: np.ndarray) -> np.ndarray:
    """Independent pure-NumPy ExLlamaV3 cb==2 MUL1 decode (exact FP16).

    Computes ``p = (state * 0x83DCD12D) mod 2^32``, sums the four unsigned bytes
    into ``0x6400`` (exact FP16 ``1024 + byte_sum``), and evaluates the fused
    multiply-add ``fma(h, 0x1eee, 0xc931)`` in exact FP64 before rounding once
    to IEEE-754 FP16.
    """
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
    """All 65,536 MUL1 FP16 codewords from the independent NumPy reference."""
    states = np.arange(65536, dtype=np.uint32)
    decoded = _decode_mul1_fp16_numpy(states)
    return torch.from_numpy(decoded.copy()).to(device=device)


def _reconstruct_mul1_native_matrix(
    trellis: torch.Tensor,
    *,
    codebook_lut: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct ``[K, N]`` weight matrix from native ``[K/16, N/16, 16*bits]`` i16 tiles."""
    device = trellis.device
    k_tiles, n_tiles, tile_i16 = trellis.shape
    bits = tile_i16 // 16
    width = 8 * bits
    words = (
        trellis.view(torch.uint16).to(torch.int64).reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)

    # Compute all 256 cyclic 16-bit windows per tile vectorized.
    idx = torch.arange(256, device=device, dtype=torch.int64)
    end_bit = (idx + 257) * bits
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit

    first = tile_u32[:, :, first_word]
    last = tile_u32[:, :, last_word]
    merged = (first << 32) | last
    states = (merged >> shift) & 0xFFFF
    vals = codebook_lut[states].to(compute_dtype)

    # Map lane*8 + j -> (n_local, k_local) matching EXL3 m16n8k16 B-fragment layout.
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
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    compute_dtype: torch.dtype,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Independent FP32 full-rotation SwiGLU MoE reference over routed experts."""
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
    for e in unique_experts:
        w_gate_cache[e] = _reconstruct_mul1_native_matrix(
            w13_proj[0, e], codebook_lut=lut, compute_dtype=compute_dtype
        ).float()
        w_up_cache[e] = _reconstruct_mul1_native_matrix(
            w13_proj[1, e], codebook_lut=lut, compute_dtype=compute_dtype
        ).float()
        w_down_cache[e] = _reconstruct_mul1_native_matrix(
            w2[e], codebook_lut=lut, compute_dtype=compute_dtype
        ).float()

    for t in range(m):
        xt = x_f32[t : t + 1]
        for slot in range(topk_ids.shape[1]):
            e = int(topk_ids[t, slot].item())
            w_scale = float(topk_weights[t, slot].item())
            g_suh = gate_suh[0 if gate_suh.shape[0] == 1 else e].float()
            u_suh = up_suh[0 if up_suh.shape[0] == 1 else e].float()
            d_svh = down_svh[0 if down_svh.shape[0] == 1 else e].float()

            xg = _apply_h128(xt * g_suh, h128)
            xu = _apply_h128(xt * u_suh, h128)
            yg = _apply_h128(xg @ w_gate_cache[e], h128) * gate_svh[e].float()
            yu = _apply_h128(xu @ w_up_cache[e], h128) * up_svh[e].float()
            if swiglu_limit is not None:
                yg = torch.clamp(yg, max=float(swiglu_limit))
                yu = torch.clamp(yu, min=-float(swiglu_limit), max=float(swiglu_limit))
            act = torch.nn.functional.silu(yg) * yu
            xd = _apply_h128(act * down_suh[e].float(), h128)
            yd = _apply_h128(xd @ w_down_cache[e], h128) * d_svh
            out[t] += w_scale * yd[0]

    return out


# ---------------------------------------------------------------------------
# CPU Contract Tests (CUDA_VISIBLE_DEVICES="" safe)
# ---------------------------------------------------------------------------


def test_mul1_codebook_registry_and_sentinels() -> None:
    assert MUL1 in CODEBOOKS
    assert CODEBOOK_SENTINELS[MUL1_MULTIPLIER] == MUL1
    assert normalize_codebook("mul1") == MUL1
    assert normalize_codebook(" MUL1 ") == MUL1
    assert normalize_codebook(0x83DCD12D) == MUL1
    assert normalize_codebook(0xCBAC1FED) == MCG

    assert codebook_requires_lut(MUL1) is False
    assert codebook_requires_lut(MCG) is False
    assert codebook_requires_lut(PROCEDURAL_NPK) is False
    assert codebook_requires_lut(LUT_E4M3) is True
    assert codebook_requires_lut(LUT_FP16) is True

    for bits in (2, 3, 4, 5, 6):
        validate_codebook_bits(MUL1, bits)

    with pytest.raises(ValueError, match="W4A8 trellis arm"):
        normalize_w4a8_arm_codebook(MUL1)


def test_mul1_marker_validation() -> None:
    mul1_u32 = torch.tensor(MUL1_MULTIPLIER, dtype=torch.uint32)
    mul1_i32 = mul1_u32.view(torch.int32)
    mcg_u32 = torch.tensor(MCG_MULTIPLIER, dtype=torch.uint32)

    assert _trellis256_marker_codebook(mcg=None, mul1=mul1_u32, codebook=None) == MUL1
    assert _trellis256_marker_codebook(mcg=None, mul1=mul1_i32, codebook="mul1") == MUL1
    assert _trellis256_marker_codebook(mcg=None, mul1=None, codebook="mul1") == MUL1
    assert (
        _trellis256_marker_codebook(mcg=None, mul1=None, codebook=MUL1_MULTIPLIER)
        == MUL1
    )

    with pytest.raises(ValueError, match="mul1_e4m3"):
        _trellis256_marker_codebook(mcg=None, mul1_e4m3=mul1_u32, codebook=None)

    with pytest.raises(ValueError, match="mutually exclusive"):
        _trellis256_marker_codebook(mcg=mcg_u32, mul1=mul1_u32, codebook=None)

    with pytest.raises(ValueError, match="expected 'mul1'"):
        _trellis256_marker_codebook(mcg=None, mul1=mcg_u32, codebook=None)

    with pytest.raises(ValueError, match="expected 'mcg'"):
        _trellis256_marker_codebook(mcg=mul1_u32, mul1=None, codebook=None)

    with pytest.raises(ValueError, match="disagrees"):
        _trellis256_marker_codebook(mcg=None, mul1=mul1_u32, codebook="mcg")


def _mul1_trellis_config(
    *, granularity: str = "uniform", expert_kind: str = "none"
) -> TrellisConfig:
    expert: dict[str, object] = {"kind": "none"}
    if expert_kind == "intermediate_hadamard":
        expert = {
            "kind": "intermediate_hadamard",
            "pre_block_size": 512,
            "post_block_size": 128,
            "sign_pattern_granularity": "per_expert",
        }
    return TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": "mul1",
            "rate": {"granularity": granularity},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": expert,
            },
        }
    )


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_mul1_fused_moe_plan_and_compile_key_isolation(bits: int) -> None:
    cfg = _mul1_trellis_config()
    assert cfg.codebook is TrellisCodebook.MUL1
    assert cfg.to_dict()["codebook"] == "mul1"

    source = TrellisSource(config=cfg, uniform_bits=bits)
    # DeepSeek-V4.1 TP=2 geometry (I=1152 is 128-aligned, not 256-aligned).
    geom = MoEGeometry(num_experts=384, hidden_size=5120, intermediate_size=1152)
    act = ActivationSpec(
        mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
    )
    plan = fused_moe.plan_weights(source=source, activation=act, geometry=geom)
    assert plan._impl.trellis_codebook == MUL1
    assert plan._impl.trellis_bits == bits
    assert plan._impl.trellis_tile_config == (64, 128, 64, 128)

    # 256-aligned shapes retain the standard (64, 256, 64, 256) tile config.
    geom_256 = MoEGeometry(num_experts=16, hidden_size=1024, intermediate_size=512)
    plan_256 = fused_moe.plan_weights(source=source, activation=act, geometry=geom_256)
    assert plan_256._impl.trellis_tile_config == (64, 256, 64, 256)

    # Compile-cache keys for mul1 and mcg must be distinct.
    k_mul1 = W4A16GemmKernel(
        size_m=8,
        size_n=512,
        size_k=512,
        num_experts=4,
        top_k=2,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MUL1,
    )
    k_mcg = W4A16GemmKernel(
        size_m=8,
        size_n=512,
        size_k=512,
        num_experts=4,
        top_k=2,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MCG,
    )
    assert k_mul1.__cache_key__ != k_mcg.__cache_key__

    f_mul1 = W4A16FusedMoeKernel(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MUL1,
    )
    f_mcg = W4A16FusedMoeKernel(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=2,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=bits,
        trellis_codebook=MCG,
    )
    assert f_mul1.__cache_key__ != f_mcg.__cache_key__
    assert f_mul1.lut_e4m3_smem is False
    assert f_mul1.trellis_direct_lut is False


def test_mul1_unsupported_paths_fail_closed() -> None:
    cfg = _mul1_trellis_config()

    with pytest.raises(ValueError, match="procedural_npk"):
        TrellisSource(config=cfg, uniform_bits=3, source_format="trellismx")

    proj_cfg = _mul1_trellis_config(granularity="per_expert_projection")
    with pytest.raises(ValueError, match="mcg codebook"):
        fused_moe.plan_weights(
            source=TrellisSource(config=proj_cfg),
            activation=ActivationSpec(
                mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=MoEGeometry(num_experts=8, hidden_size=512, intermediate_size=256),
        )

    had_cfg = _mul1_trellis_config(expert_kind="intermediate_hadamard")
    with pytest.raises(NotImplementedError, match="lut_e4m3"):
        fused_moe.plan_weights(
            source=TrellisSource(config=had_cfg, uniform_bits=3),
            activation=ActivationSpec(
                mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=MoEGeometry(num_experts=8, hidden_size=512, intermediate_size=256),
        )

    with pytest.raises(ValueError, match="MCG or MUL1"):
        compile_mixed_trellis3(
            size_m=1,
            hidden_size=512,
            intermediate_size=256,
            top_k=2,
            tier0_num_experts=2,
            tier1_num_experts=2,
            tier2_num_experts=2,
            tier0_bits=3,
            tier1_bits=4,
            tier2_bits=5,
            trellis_codebook="procedural_npk",
            max_m_blocks=2,
            force_tile_config=(128, 128, 128, 128),
            sms=120,
            max_shared_mem=w4a16_config._DEFAULT_MAX_SHARED_MEM,
        )


def test_mul1_trellis_linear_tuning_and_zero_lut_memory() -> None:
    device = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    for layout in ("native", "p24_k", "p33_k", "p24_n", "p33_n"):
        paired = layout != "native"
        axis = layout[-1] if paired else None
        bit_list = (3,) if paired else (2, 3, 4, 5, 6)
        for bits in bit_list:
            q = TrellisQuery(
                max_rows=16,
                in_features=256 if axis == "k" else 1024,
                out_features=256 if axis == "n" else 1024,
                input_dtype="float16",
                compute_dtype="float16",
                output_dtype="float16",
                codebook=MUL1,
                bits=bits,
                weight_layout=layout,
                pair_kind=layout[:3].upper() if paired else None,
                rate_axis=axis,
            )
            assert _lut_memory(q, device) is None
            default = TRELLIS_LINEAR_TUNING.default_config(q, device)
            for effort in ("off", "default", "audit"):
                active = replace(q, autotune_effort=effort)
                choices = {
                    cfg for _, cfg in TRELLIS_LINEAR_TUNING.choices(active, device)
                }
                assert default in choices
                if effort == "off":
                    assert choices == {default}


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_mul1_exl3_checkpoint_cpu_roundtrip(tmp_path, bits: int) -> None:
    cfg = Exl3SynthConfig(
        codebook=MUL1,
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        moe_layer_indices=(0,),
        bits=bits,
        per_expert_input_rotations=True,
        extent_alignment_slots=4,
        seed=10 + bits,
    )
    manifest = write_exl3_checkpoint(tmp_path, cfg)
    reloaded = read_exl3_manifest(tmp_path)
    assert reloaded == manifest
    assert reloaded.codebook == MUL1
    assert reloaded.codebook_seed == MUL1_MULTIPLIER

    layer = read_exl3_layer(
        tmp_path, reloaded, 0, first_slot=0, slot_count=8, verify_sha=True
    )
    source, weights = trellis_from_exl3(layer)
    assert source.config.codebook is TrellisCodebook.MUL1
    assert source.uniform_bits == bits
    assert int(weights.rate.item()) == bits * 17


# ---------------------------------------------------------------------------
# GPU Parity & CUDA-Graph Tests (SM120/SM121)
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize("use_stream", [False, True])
@pytest.mark.parametrize("to_bf16", [False, True])
def test_mul1_intrinsic_bit_exact_all_65536_states(
    use_stream: bool, to_bf16: bool
) -> None:
    """Verify PTX MUL1 intrinsics bit-for-bit across all 65,536 16-bit states."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Uint32
    from b12x._lib.intrinsics.trellis import (
        packed_dequant_mul1_stream_to_bfloat2x4,
        packed_dequant_mul1_stream_to_half2x4,
        packed_dequant_mul1_to_bfloat2x4,
        packed_dequant_mul1_to_half2x4,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.execution import current_cuda_stream

    # Construct 65,536 states using bits=2 so every 16-bit state appears as w7
    # (low 16 bits of win_a / stream_lo) and also verify w0..w6 extraction by
    # packing known random 32-bit/64-bit inputs covering all 8 lanes.
    device = torch.device("cuda", torch.cuda.current_device())
    n_groups = 65536
    states = torch.arange(n_groups, dtype=torch.int64, device=device)
    # Put state s in w7 (bits 0..15 of word0); fill upper bits with deterministic mix
    # so w6..w0 exercise non-trivial shift extractions across all 8 outputs.
    rng = torch.Generator(device="cpu").manual_seed(0x83DCD12D)
    hi_bits = torch.randint(
        0, 1 << 16, (n_groups,), generator=rng, dtype=torch.int64
    ).to(device)
    word0 = (states | (hi_bits << 16)).to(torch.uint32)
    word1 = torch.randint(0, 1 << 32, (n_groups,), generator=rng, dtype=torch.int64).to(
        device=device, dtype=torch.uint32
    )

    bits = 6 if use_stream else 3
    out_u32 = torch.full((n_groups, 4), 0x7E007E00, dtype=torch.uint32, device=device)

    @cute.kernel
    def _probe_kernel(w0, w1, out):
        tid = (
            cute.arch.thread_idx()[0]
            + cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
        )
        if tid < Int32(n_groups):
            a = Uint32(w0[tid])
            b = Uint32(w1[tid])
            if cutlass.const_expr(use_stream):
                if cutlass.const_expr(to_bf16):
                    o0, o1, o2, o3 = packed_dequant_mul1_stream_to_bfloat2x4(a, b, bits)
                else:
                    o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(a, b, bits)
            else:
                if cutlass.const_expr(to_bf16):
                    o0, o1, o2, o3 = packed_dequant_mul1_to_bfloat2x4(a, b, bits)
                else:
                    o0, o1, o2, o3 = packed_dequant_mul1_to_half2x4(a, b, bits)
            out[tid, 0] = o0
            out[tid, 1] = o1
            out[tid, 2] = o2
            out[tid, 3] = o3

    @cute.jit
    def _launch(w0, w1, out, stream):
        _probe_kernel(w0, w1, out).launch(
            grid=(n_groups // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    compiled = cute.compile(
        _launch,
        cute.runtime.from_dlpack(word0, assumed_align=16),
        cute.runtime.from_dlpack(word1, assumed_align=16),
        cute.runtime.from_dlpack(out_u32, assumed_align=16),
        current_cuda_stream(),
    )
    compiled(
        cute.runtime.from_dlpack(word0, assumed_align=16),
        cute.runtime.from_dlpack(word1, assumed_align=16),
        cute.runtime.from_dlpack(out_u32, assumed_align=16),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(device)

    actual_u16 = out_u32.view(torch.uint16).reshape(n_groups, 8).cpu().numpy()

    w0_np = word0.cpu().numpy().astype(np.uint64)
    w1_np = word1.cpu().numpy().astype(np.uint64)
    expected_states = np.empty((n_groups, 8), dtype=np.uint32)
    if use_stream:
        stream64 = w0_np | (w1_np << np.uint64(32))
        for k in range(8):
            # o0=(w0,w1), ..., o3=(w6,w7), with w_{7-k} at shift k*bits
            expected_states[:, 7 - k] = (
                (stream64 >> np.uint64(k * bits)) & np.uint64(0xFFFF)
            ).astype(np.uint32)
    else:
        for k in range(4):
            expected_states[:, 7 - k] = (
                (w0_np >> np.uint64(k * bits)) & np.uint64(0xFFFF)
            ).astype(np.uint32)
            expected_states[:, 3 - k] = (
                (w1_np >> np.uint64(k * bits)) & np.uint64(0xFFFF)
            ).astype(np.uint32)

    expected_fp16 = _decode_mul1_fp16_numpy(expected_states)
    if to_bf16:
        expected_u16 = (
            torch.from_numpy(expected_fp16.copy())
            .float()
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
    else:
        expected_u16 = expected_fp16.view(np.uint16)

    np.testing.assert_array_equal(actual_u16, expected_u16)


def _run_mul1_moe_and_check_parity(
    *,
    m: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    bits: int,
    dtype: torch.dtype,
    tile_config: tuple[int, int, int, int],
    seed: int,
    monkeypatch: pytest.MonkeyPatch,
    check_cuda_graph: bool = False,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Assert ZERO LUT allocation/lookup for MUL1.
    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    w13 = torch.randint(
        -32768,
        32767,
        (2, num_experts, hidden // 16, intermediate // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32767,
        (num_experts, intermediate // 16, hidden // 16, 16 * bits),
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
    assert prepared.trellis_codebook == MUL1

    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=dtype
    )
    router_logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(router_logits, k=top_k, dim=-1)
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
    assert buffers.rotation_a_gate is not None
    assert buffers.rotation_a_up is not None
    output = buffers.output
    output.fill_(float("nan"))

    def _invoke() -> torch.Tensor:
        return w4a16_execution.run_w4a16_moe(
            x,
            prepared,
            topk_weights,
            topk_ids,
            activation="silu",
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
        )

    actual = _invoke().clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    ref = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13,
        w2=w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
    )
    actual_f32 = actual.float()
    cos = torch.nn.functional.cosine_similarity(
        actual_f32.reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual_f32 - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    if dtype == torch.float16:
        assert cos > 0.9999, f"fp16 cosine too low: {cos} (rel_l2={rel_l2})"
        assert rel_l2 < 1.5e-2, f"fp16 rel_l2 too high: {rel_l2} (cos={cos})"
    else:
        assert cos > 0.9995, f"bf16 cosine too low: {cos} (rel_l2={rel_l2})"
        assert rel_l2 < 3.5e-2, f"bf16 rel_l2 too high: {rel_l2} (cos={cos})"

    if check_cuda_graph:
        # Warm up once more, capture into a CUDAGraph, poison output with NaN, replay.
        _invoke()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _invoke()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, actual, atol=0.0, rtol=0.0)


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [1, 4, 8, 32, 64, 256, 512])
def test_w4a16_mul1_moe_parity_decode_and_prefill(
    bits: int,
    dtype: torch.dtype,
    m: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_mul1_moe_and_check_parity(
        m=m,
        hidden=512,
        intermediate=256,
        num_experts=8,
        top_k=2,
        bits=bits,
        dtype=dtype,
        tile_config=(64, 256, 64, 256),
        seed=1000 + bits * 100 + m + (1 if dtype == torch.float16 else 0),
        monkeypatch=monkeypatch,
    )


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("m", [1, 8, 64])
def test_w4a16_mul1_moe_deepseek_v41_geometry_and_cuda_graph(
    bits: int,
    m: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepSeek-V4.1 TP=2 (H=5120, I=1152, top_k=6) parity & CUDAGraph."""
    _run_mul1_moe_and_check_parity(
        m=m,
        hidden=5120,
        intermediate=1152,
        num_experts=16,
        top_k=6,
        bits=bits,
        dtype=torch.bfloat16,
        tile_config=(64, 128, 64, 128),
        seed=4100 + bits * 100 + m,
        monkeypatch=monkeypatch,
        check_cuda_graph=True,
    )


@requires_sm12x
def test_w4a16_mul1_moe_deepseek_v41_full_384_experts_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full E=384, H=5120, I=1152, top_k=6 DeepSeek-V4.1 TP=2 layer."""
    _run_mul1_moe_and_check_parity(
        m=4,
        hidden=5120,
        intermediate=1152,
        num_experts=384,
        top_k=6,
        bits=3,
        dtype=torch.bfloat16,
        tile_config=(64, 128, 64, 128),
        seed=41384,
        monkeypatch=monkeypatch,
        check_cuda_graph=True,
    )


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_w4a16_mul1_exl3_checkpoint_e2e_parity(
    tmp_path, bits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end EXL3-v1 MUL1 checkpoint write -> read -> prepare -> execute."""
    device = torch.device("cuda", torch.cuda.current_device())

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    hidden, intermediate, experts, m, top_k = 512, 256, 4, 8, 2
    cfg = Exl3SynthConfig(
        codebook=MUL1,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        moe_layer_indices=(0,),
        bits=bits,
        per_expert_input_rotations=True,
        extent_alignment_slots=4,
        seed=700 + bits,
    )
    manifest = write_exl3_checkpoint(tmp_path, cfg)
    layer = read_exl3_layer(
        tmp_path, manifest, 0, first_slot=0, slot_count=intermediate // 32
    )
    prepared = prepare_exl3_moe_weights(
        layer, activation="silu", device=device, params_dtype=torch.float16
    )
    assert prepared.trellis_codebook == MUL1

    # Recover [2, E, H/16, I/16, 16*bits] and [E, I/16, H/16, 16*bits] from prepared flat buffers
    # only for the independent reference decoder.
    w13_proj = prepared.w13.view(torch.int16).reshape(
        2, experts, hidden // 16, intermediate // 16, 16 * bits
    )
    w2 = prepared.w2.view(torch.int16).reshape(
        experts, intermediate // 16, hidden // 16, 16 * bits
    )

    gen = torch.Generator(device="cpu").manual_seed(900 + bits)
    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.float16
    )
    logits = torch.randn((m, experts), generator=gen, dtype=torch.float32)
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
    buffers.output.fill_(float("nan"))
    actual = w4a16_execution.run_w4a16_moe(
        x,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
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
    ).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    ref = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13_proj,
        w2=w2,
        gate_suh=prepared.gate_suh,
        up_suh=prepared.up_suh,
        intermediate_rotations=prepared.intermediate_rotations,
        down_svh=prepared.down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
    )
    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.9999, f"EXL3 MUL1 K{bits} cosine too low: {cos}"
    assert rel_l2 < 1.5e-2, f"EXL3 MUL1 K{bits} rel_l2 too high: {rel_l2}"


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_trellis_linear_mul1_parity_and_cuda_graph(
    bits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dense trellis_linear MUL1 marker path, zero LUT, and CUDAGraph."""

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(
            f"MUL1 dense linear must not allocate a LUT: {args} {kwargs}"
        )

    monkeypatch.setattr(w4a16_config, "_trellis256_execution_lut", _forbid_lut)

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(2026 + bits)
    m, k_dim, n_dim = 8, 512, 512
    trellis = torch.randint(
        -32768,
        32767,
        (k_dim // 16, n_dim // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    suh = torch.ones((k_dim,), dtype=torch.float16, device=device)
    svh = torch.ones((n_dim,), dtype=torch.float16, device=device)
    marker = torch.tensor(MUL1_MULTIPLIER, dtype=torch.uint32, device=device)
    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, mul1=marker, params_dtype=torch.float16
    )
    assert weight.trellis_codebook == MUL1

    x = (torch.randn((m, k_dim), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.float16
    )

    def _identity_hadamard(source, destination, _ls, _rs, _scale):
        destination.copy_(source)

    output = torch.full((m, n_dim), float("nan"), dtype=torch.float16, device=device)
    gemm_output = torch.empty_like(output)
    rotated_f16 = torch.empty_like(x)
    c_tmp = torch.empty((1 << 20,), dtype=torch.float32, device=device)
    kwargs = {
        "output": output,
        "gemm_output": gemm_output,
        "rotated_f16": rotated_f16,
    }
    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=x.dtype,
        output_mode="provided",
        c_tmp_mode="provided",
        hadamard_128=_identity_hadamard,
        rotated_f16_provided=True,
        gemm_output_provided=True,
    )
    plan = trellis_linear.plan(
        query, weight=weight, c_tmp=c_tmp, hadamard_128=_identity_hadamard
    )
    req = plan.request(
        name=f"trellis_mul1_k{bits}",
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
    w_ref = _reconstruct_mul1_native_matrix(
        trellis, codebook_lut=lut, compute_dtype=torch.float16
    ).float()
    ref = x.float() @ w_ref
    cos = torch.nn.functional.cosine_similarity(
        eager.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(eager.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.99995, f"trellis_linear MUL1 K{bits} cosine={cos}"
    assert rel_l2 < 5e-3, f"trellis_linear MUL1 K{bits} rel_l2={rel_l2}"


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("m", [1, 64])
def test_w4a16_mul1_moe_bf16_mma_arm_parity(
    bits: int, m: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the non-rotated BF16 MMA MUL1 dequant path across K2..K6."""
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(6000 + bits * 100 + m)

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    hidden, intermediate, num_experts, top_k = 512, 256, 8, 2
    tile_config = (64, 256, 64, 256)
    w13 = torch.randint(
        -32768,
        32767,
        (2, num_experts, hidden // 16, intermediate // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32767,
        (num_experts, intermediate // 16, hidden // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    prepared = prepare_trellis256_moe_weights(
        w13,
        w2,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=num_experts,
        activation="silu",
        fc1_tile_n=tile_config[1],
        fc2_tile_n=tile_config[3],
        params_dtype=torch.bfloat16,
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        codebook=MUL1,
        tile_config=tile_config,
    )
    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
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
        dtype=torch.bfloat16,
        device=device,
        full_rotation=False,
    )
    buffers.output.fill_(float("nan"))
    actual = w4a16_execution.run_w4a16_moe(
        x,
        prepared,
        topk_weights,
        topk_ids,
        activation="silu",
        intermediate_cache13=buffers.intermediate_cache13,
        intermediate_cache2=buffers.intermediate_cache2,
        output=buffers.output,
        fc1_c_tmp=buffers.fc1_c_tmp,
        fc2_c_tmp=buffers.fc2_c_tmp,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        full_rotation=False,
    ).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    lut = _mul1_lut_fp16_torch(device)
    ref = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    for t in range(m):
        xt = x[t : t + 1].float()
        for slot in range(top_k):
            e = int(topk_ids[t, slot].item())
            w_scale = float(topk_weights[t, slot].item())
            wg = _reconstruct_mul1_native_matrix(
                w13[0, e], codebook_lut=lut, compute_dtype=torch.bfloat16
            ).float()
            wu = _reconstruct_mul1_native_matrix(
                w13[1, e], codebook_lut=lut, compute_dtype=torch.bfloat16
            ).float()
            wd = _reconstruct_mul1_native_matrix(
                w2[e], codebook_lut=lut, compute_dtype=torch.bfloat16
            ).float()
            act = torch.nn.functional.silu(xt @ wg) * (xt @ wu)
            ref[t] += w_scale * (act @ wd)[0]

    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.9995, f"bf16 MMA MUL1 K{bits} m={m} cosine={cos}"
    assert rel_l2 < 3.5e-2, f"bf16 MMA MUL1 K{bits} m={m} rel_l2={rel_l2}"


def test_w4a16_intermediate_rotation_swiglu_limit_contract() -> None:
    common = dict(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        num_experts=8,
        top_k=2,
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=16,
        max_m_blocks=16,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=3,
        trellis_codebook=MUL1,
        intermediate_rotation=True,
        full_rotation=True,
    )
    k_unclamped = W4A16FusedMoeKernel(activation="silu", swiglu_limit=None, **common)
    k_clamped = W4A16FusedMoeKernel(activation="silu", swiglu_limit=10.0, **common)
    assert k_clamped.has_swiglu_limit is True
    assert k_clamped.swiglu_limit == 10.0
    assert k_clamped.__cache_key__ != k_unclamped.__cache_key__

    with pytest.raises(ValueError, match="swiglu_limit"):
        W4A16FusedMoeKernel(activation="situ", swiglu_limit=10.0, **common)
    with pytest.raises(ValueError, match="intermediate_rotation"):
        W4A16FusedMoeKernel(activation="geglu", swiglu_limit=None, **common)
    with pytest.raises(ValueError, match="intermediate_rotation"):
        W4A16FusedMoeKernel(
            activation="swigluoai_uninterleave", swiglu_limit=10.0, **common
        )


@requires_sm12x
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_w4a16_mul1_moe_swiglu_limit_parity_and_cuda_graph(
    bits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full-rotation EXL3 MUL1 enforces swiglu_limit=10.0 and captures in CUDAGraph."""
    device = torch.device("cuda", torch.cuda.current_device())

    def _forbid_lut(*args, **kwargs):
        raise AssertionError(f"MUL1 must not request an execution LUT: {args} {kwargs}")

    monkeypatch.setattr(w4a16_fused_launch, "_trellis256_execution_lut", _forbid_lut)

    hidden, intermediate, num_experts, m, top_k = 512, 256, 8, 8, 2
    tile_config = (64, 256, 64, 256)
    swiglu_limit = 10.0
    gen = torch.Generator(device="cpu").manual_seed(9100 + bits)

    w13 = torch.randint(
        -32768,
        32767,
        (2, num_experts, hidden // 16, intermediate // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32767,
        (num_experts, intermediate // 16, hidden // 16, 16 * bits),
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

    # Large input amplitude guarantees gate/up projections exceed +-10.0 so clamping is exercised.
    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 1.5).to(
        device=device, dtype=torch.bfloat16
    )
    router_logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(router_logits, k=top_k, dim=-1)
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
    output = buffers.output
    output.fill_(float("nan"))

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
        )

    actual = _invoke().clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()

    ref_clamped = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13,
        w2=w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
        swiglu_limit=swiglu_limit,
    )
    ref_unclamped = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13,
        w2=w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
        swiglu_limit=None,
    )

    cos = torch.nn.functional.cosine_similarity(
        actual.float().reshape(-1), ref_clamped.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(actual.float() - ref_clamped)
        / torch.linalg.norm(ref_clamped).clamp_min(1e-6)
    ).item()
    unclamped_diff = (
        torch.linalg.norm(ref_clamped - ref_unclamped)
        / torch.linalg.norm(ref_unclamped).clamp_min(1e-6)
    ).item()
    assert unclamped_diff > 0.25, (
        f"test inputs did not exercise clamping: diff={unclamped_diff}"
    )
    assert cos > 0.9998, f"clamped EXL3 MUL1 K{bits} cosine={cos}"
    assert rel_l2 < 1.5e-2, f"clamped EXL3 MUL1 K{bits} rel_l2={rel_l2}"

    # Verify CUDAGraph capture & replay is bit-exact.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _invoke()
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(output, actual, atol=0.0, rtol=0.0)


def test_mul1_public_plan_tile_fallback_and_pool_key_and_guards() -> None:
    from dataclasses import fields

    from b12x._lib.intrinsics.trellis import (
        packed_dequant_mul1_to_bfloat2x4,
        packed_dequant_mul1_to_half2x4,
    )
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
    from b12x.moe.fused_moe._impl import _workspace_pool_key

    # 1. Public MoEWeightPreparationPlan falls back to (64, 128, 64, 128) when H or I % 256 != 0.
    from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights as plan_moe_weights

    p_i1152 = plan_moe_weights(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=MUL1,
    )
    assert p_i1152.trellis_tile_config == (64, 128, 64, 128)
    p_h5248 = plan_moe_weights(
        num_experts=8,
        hidden_size=5248,
        intermediate_size=1024,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=MUL1,
    )
    assert p_h5248.trellis_tile_config == (64, 128, 64, 128)
    p_256 = plan_moe_weights(
        num_experts=8,
        hidden_size=5120,
        intermediate_size=2304,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=MUL1,
    )
    assert p_256.trellis_tile_config == (64, 256, 64, 256)

    # 4. Non-stream 32-bit window MUL1 intrinsics reject 6-bit payloads.
    with pytest.raises(ValueError, match="32-bit window MUL1 bitrate"):
        packed_dequant_mul1_to_half2x4(0, 0, bits=6)
    with pytest.raises(ValueError, match="32-bit window MUL1 bitrate"):
        packed_dequant_mul1_to_bfloat2x4(0, 0, bits=6)

    # 5. Two-tier mixed Trellis compiler rejects MUL1 fail-closed.
    with pytest.raises(ValueError, match="MUL1"):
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
            trellis_codebook=MUL1,
        )

    # 6. Legacy workspace pool key distinguishes trellis_bits and trellis_codebook.
    common = dict(
        quant_mode="w4a16",
        activation="silu",
        state_E=384,
        weight_E=384,
        max_rows=64,
        k=5120,
        n=1152,
        num_topk=6,
        device=torch.device("cuda", 0),
        dtype=torch.bfloat16,
        source_format="b12x_trellis",
    )
    k_mul1_3 = _workspace_pool_key(
        "w4a16", trellis_bits=3, trellis_codebook=MUL1, **common
    )
    k_mul1_2 = _workspace_pool_key(
        "w4a16", trellis_bits=2, trellis_codebook=MUL1, **common
    )
    k_mcg_3 = _workspace_pool_key(
        "w4a16", trellis_bits=3, trellis_codebook=MCG, **common
    )
    assert k_mul1_3 != k_mul1_2
    assert k_mul1_3 != k_mcg_3

    # 7. Dataclass positional compatibility: mul1 stays at the end of PreparedTrellis256DenseWeight.
    assert fields(PreparedTrellis256DenseWeight)[-1].name == "mul1"


@requires_sm12x
def test_mul1_typed_bf16_default_rotation_dtype_and_swiglu_limit_e2e() -> None:
    """Verify typed fused_moe API works with io_dtype=bf16, rotation_dtype=None, and swiglu_limit=10.0."""
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = _mul1_trellis_config()
    hidden, intermediate, num_experts, top_k, bits, m = 512, 384, 8, 2, 3, 4
    source = TrellisSource(config=cfg, uniform_bits=bits)
    geom = MoEGeometry(
        num_experts=num_experts, hidden_size=hidden, intermediate_size=intermediate
    )
    # Intentionally omit rotation_dtype (None) and pass swiglu_limit=10.0 on non-256-aligned I=384.
    act = ActivationSpec(
        mode=ActivationMode.A16,
        nonlinearity="silu",
        swiglu_limit=10.0,
        io_dtype=torch.bfloat16,
    )
    wp = fused_moe.plan_weights(source=source, activation=act, geometry=geom)
    assert wp._impl.trellis_tile_config == (64, 128, 64, 128)

    gen = torch.Generator(device="cpu").manual_seed(9555)
    slots = intermediate // 32
    section = (hidden // 16) * 64 * bits
    codes = torch.randint(
        0, 256, (slots, num_experts * 3 * section), generator=gen, dtype=torch.uint8
    )
    scales_h = (0.75 + 0.5 * torch.rand((num_experts, 2, hidden), generator=gen)).to(
        device=device, dtype=torch.float16
    )
    scales_i = (
        0.75 + 0.5 * torch.rand((num_experts, 3, intermediate), generator=gen)
    ).to(device=device, dtype=torch.float16)
    scales_o = (0.75 + 0.5 * torch.rand((num_experts, hidden), generator=gen)).to(
        device=device, dtype=torch.float16
    )
    tw = fused_moe.TrellisWeights(
        codes=codes,
        rate=torch.tensor([0x33], dtype=torch.uint8),
        input_scales=fused_moe.ScaleFactors(vectors=scales_h),
        intermediate_scales=fused_moe.ScaleFactors(vectors=scales_i),
        output_scales=fused_moe.ScaleFactors(vectors=scales_o),
    )
    pe = fused_moe.prepare_weights(plan=wp, weights=tw, device=device)
    assert pe.representation is not None
    assert pe.representation.value.params_dtype == torch.float16

    # Reject mul1 + intermediate_hadamard directly at prepare_trellis_weights boundary.
    cfg_ih = _mul1_trellis_config(expert_kind="intermediate_hadamard")
    with pytest.raises(ValueError, match="intermediate_hadamard"):
        from b12x.moe.fused_moe.trellis import prepare_trellis_weights

        prepare_trellis_weights(
            TrellisSource(config=cfg_ih, uniform_bits=bits),
            tw,
            activation="silu",
            params_dtype=torch.float16,
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            device=device,
        )

    ep = fused_moe.plan_execution(
        experts=pe,
        capacity=fused_moe.ExecutionCapacity(max_tokens=m, top_k=top_k),
    )
    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 1.5).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_ids = topk_ids.to(device=device, dtype=torch.int32)
    output = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)

    def _alloc_scratch(specs):
        return {
            spec.name: torch.empty(spec.nbytes, dtype=torch.uint8, device=device)
            for spec in specs
        }

    def _make_call(state):
        scratch = _alloc_scratch(state.scratch.scratch_specs())
        binding = state.bind(
            a=x,
            experts=pe,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            scratch=scratch,
        )
        return PreparedCall(run=lambda: state.run(binding=binding))

    req = ep.request(
        name="mul1_typed_bf16_swiglu10",
        prepare_call=_make_call,
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((req,))
        output.fill_(float("nan"))
        scratch = _alloc_scratch(ep.scratch_specs())
        binding = fused_moe.bind(
            a=x,
            experts=pe,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            scratch=scratch,
            plan=ep,
        )
        fused_moe.run(binding=binding)
        torch.cuda.synchronize(device)

    assert torch.isfinite(output).all()
    rep = pe.representation.value
    w13 = rep.w13.view(torch.int16).reshape(
        2, num_experts, hidden // 16, intermediate // 16, 16 * bits
    )
    w2 = rep.w2.view(torch.int16).reshape(
        num_experts, intermediate // 16, hidden // 16, 16 * bits
    )
    ref = _reference_full_rotation_mul1_moe(
        x,
        w13_proj=w13,
        w2=w2,
        gate_suh=rep.gate_suh,
        up_suh=rep.up_suh,
        intermediate_rotations=rep.intermediate_rotations,
        down_svh=rep.down_svh,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        compute_dtype=torch.float16,
        swiglu_limit=10.0,
    )
    cos = torch.nn.functional.cosine_similarity(
        output.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (
        torch.linalg.norm(output.float() - ref) / torch.linalg.norm(ref).clamp_min(1e-6)
    ).item()
    assert cos > 0.9998, f"typed BF16 MUL1 swiglu_limit=10 cosine={cos}"
    assert rel_l2 < 1.5e-2, f"typed BF16 MUL1 swiglu_limit=10 rel_l2={rel_l2}"


def test_mul1_legacy_workspace_pool_lookup_non_trellis_and_trellis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify legacy workspace-pool lookup and core workspace planning for non-Trellis and MUL1 plans."""
    from types import SimpleNamespace

    from b12x.moe.fused_moe import _impl as fused_moe_impl
    from b12x.moe.fused_moe._impl import (
        MoeDecodeConfig,
        TPMoEScratchCaps,
        TPMoEWorkspacePool,
        TPW4A16Workspace,
        _plan_core_workspace,
        _resolve_workspace,
        _workspace_pool_key,
        materialize_tp_moe_arena_workspaces,
        plan_b12x_fp4_moe_weights,
        plan_tp_moe_execution,
    )

    device = torch.device("cuda", 0)
    decode_cfg = MoeDecodeConfig(
        backend="w4a16", route_planner="internal", max_active_clusters=None
    )
    wp_fp4 = plan_b12x_fp4_moe_weights(
        num_experts=8,
        hidden_size=512,
        intermediate_size=256,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
    )
    plan_fp4 = plan_tp_moe_execution(
        num_tokens=4,
        num_topk=2,
        device=device,
        quant_mode="w4a16",
        weight_plan=wp_fp4,
        decode_config=decode_cfg,
    )
    assert plan_fp4.trellis_bits is None
    assert plan_fp4.trellis_codebook is None
    assert plan_fp4.trellis_tile_config is None

    wp_k3 = plan_b12x_fp4_moe_weights(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=MUL1,
    )
    wp_k2 = plan_b12x_fp4_moe_weights(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        activation="silu",
        params_dtype=torch.bfloat16,
        quant_modes="w4a16",
        source_format="exl3",
        trellis_bits=2,
        trellis_codebook=MUL1,
    )
    plan_k3 = plan_tp_moe_execution(
        num_tokens=4,
        num_topk=6,
        device=device,
        quant_mode="w4a16",
        weight_plan=wp_k3,
        decode_config=decode_cfg,
    )
    plan_k2 = plan_tp_moe_execution(
        num_tokens=4,
        num_topk=6,
        device=device,
        quant_mode="w4a16",
        weight_plan=wp_k2,
        decode_config=decode_cfg,
    )
    assert plan_k3.trellis_bits == 3 and plan_k3.trellis_codebook == MUL1
    assert plan_k3.trellis_tile_config == (64, 128, 64, 128)
    assert plan_k2.trellis_bits == 2 and plan_k2.trellis_codebook == MUL1
    assert plan_k2.trellis_tile_config == (64, 128, 64, 128)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 1))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(
            major=12,
            minor=1,
            multi_processor_count=48,
            shared_memory_per_block_optin=101376,
        ),
    )
    monkeypatch.setattr(
        fused_moe_impl, "get_active_sm_count", lambda _dev=None, **_kw: 48
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # _plan_core_workspace fallback selects (64, 128, 64, 128) when n % 256 != 0 and tile_config is None.
    core_k3 = _plan_core_workspace(
        plan_k3.implementation,
        plan_k3.quant_mode,
        plan_k3.state_E,
        plan_k3.weight_E,
        plan_k3.k,
        plan_k3.n,
        plan_k3.num_topk,
        plan_k3.device,
        plan_k3.dtype,
        routed_rows=plan_k3.routed_rows,
        max_rows=plan_k3.max_rows,
        activation=plan_k3.activation,
        source_format=plan_k3.spec.source_format,
        trellis_bits=3,
        trellis_codebook=MUL1,
        trellis_tile_config=None,
    )
    assert core_k3.trellis_tile_config == (64, 128, 64, 128)

    # Frozen-pool miss raises RuntimeError (not AttributeError) for non-Trellis & MUL1 plans.
    empty_pool = TPMoEWorkspacePool(frozen=True)
    for p in (plan_fp4, plan_k3, plan_k2):
        with pytest.raises(RuntimeError, match="frozen MoE workspace pool"):
            _resolve_workspace(
                empty_pool,
                plan=p,
                a1_gscale=torch.ones((), dtype=torch.float32),
                a2_gscale=torch.ones((), dtype=torch.float32),
                input_scales_static=True,
            )

    monkeypatch.setattr(fused_moe_impl, "_validate_workspace", lambda *a, **kw: None)
    pool = TPMoEWorkspacePool(frozen=True)
    for p in (plan_fp4, plan_k3, plan_k2):
        key = _workspace_pool_key(
            p.implementation,
            quant_mode=p.quant_mode,
            activation=p.activation,
            state_E=p.state_E,
            weight_E=p.weight_E,
            max_rows=p.max_rows,
            k=p.k,
            n=p.n,
            num_topk=p.num_topk,
            device=p.device,
            dtype=p.dtype,
            source_format=p.spec.source_format,
            trellis_bits=p.trellis_bits,
            trellis_codebook=p.trellis_codebook,
            trellis_tile_config=p.trellis_tile_config,
        )
        sentinel = SimpleNamespace(state_E=p.state_E, max_rows=p.max_rows)
        pool.workspaces[key] = sentinel
        resolved = _resolve_workspace(
            pool,
            plan=p,
            a1_gscale=torch.ones((), dtype=torch.float32),
            a2_gscale=torch.ones((), dtype=torch.float32),
            input_scales_static=True,
        )
        assert resolved is sentinel
    assert len(pool.workspaces) == 3

    # Also exercise materialize_tp_moe_arena_workspaces key selection for both non-Trellis and MUL1.
    arena_pool = TPMoEWorkspacePool(frozen=False)
    selected_plans: list[tuple] = []

    def _fake_allocate_core_arena(core_plan, *a, **kw):
        return SimpleNamespace(plan=core_plan)

    def _fake_materialize_ws(core_plan, core_arena, *a, **kw):
        selected_plans.append(
            (
                core_plan.trellis_bits,
                core_plan.trellis_codebook,
                core_plan.trellis_tile_config,
            )
        )
        ws = object.__new__(TPW4A16Workspace)
        ws.state_E = core_plan.state_E
        ws.max_rows = core_plan.max_rows
        return ws

    monkeypatch.setattr(
        fused_moe_impl, "_allocate_core_arena", _fake_allocate_core_arena
    )
    monkeypatch.setattr(
        fused_moe_impl, "_materialize_workspace_from_core_arena", _fake_materialize_ws
    )
    monkeypatch.setattr(
        fused_moe_impl, "_prewarm_w4a16_planned_launches", lambda *a, **kw: None
    )
    for wp, topk in ((wp_fp4, 2), (wp_k3, 6), (wp_k2, 6)):
        caps = TPMoEScratchCaps(
            max_tokens=4,
            num_topk=topk,
            device=device,
            weight_plan=wp,
            quant_mode="w4a16",
            decode_config=decode_cfg,
            core_token_counts=(4,),
        )
        materialize_tp_moe_arena_workspaces(arena_pool, caps=caps)
    assert len(arena_pool.workspaces) == 3
    assert selected_plans == [
        (3, None, None),
        (3, MUL1, (64, 128, 64, 128)),
        (2, MUL1, (64, 128, 64, 128)),
    ]

    # Two valid MUL1 plans with the same geometry but distinct 128 vs 256 tile configs must not collide.
    key_128 = _workspace_pool_key(
        "w4a16",
        quant_mode="w4a16",
        activation="silu",
        state_E=8,
        weight_E=8,
        max_rows=16,
        k=512,
        n=512,
        num_topk=2,
        device=device,
        dtype=torch.bfloat16,
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=MUL1,
        trellis_tile_config=(64, 128, 64, 128),
    )
    key_256 = _workspace_pool_key(
        "w4a16",
        quant_mode="w4a16",
        activation="silu",
        state_E=8,
        weight_E=8,
        max_rows=16,
        k=512,
        n=512,
        num_topk=2,
        device=device,
        dtype=torch.bfloat16,
        source_format="exl3",
        trellis_bits=3,
        trellis_codebook=MUL1,
        trellis_tile_config=(64, 256, 64, 256),
    )
    assert key_128 != key_256


def test_moe_decode_query_trellis_identity_and_validation() -> None:
    """MoeDecodeQuery carries trellis weight-plan identity so mixed-bitrate layers do not coalesce."""
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery, TUNING
    from b12x.preparation import FrozenMapping

    base = MoeDecodeQuery(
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
    )
    encoded_base = base.to_dict()
    for field_name in (
        "trellis_bits",
        "trellis_tile_config",
        "intermediate_hadamard",
        "trellis_codebook",
        "trellis_rate_granularity",
        "trellis_pair_kinds",
        "intermediate_hadamard_blocks",
    ):
        assert field_name not in encoded_base

    q_k3 = MoeDecodeQuery(
        **{
            **base.__dict__,
            "trellis_bits": 3,
            "trellis_tile_config": (64, 128, 64, 128),
            "intermediate_hadamard": True,
            "trellis_codebook": MUL1,
            "trellis_rate_granularity": "layer",
            "trellis_pair_kinds": ("k3_k4", "k2_k3"),
            "intermediate_hadamard_blocks": (128, 128),
        }
    )
    q_k2 = MoeDecodeQuery(**{**q_k3.__dict__, "trellis_bits": 2})
    q_lut = MoeDecodeQuery(**{**q_k3.__dict__, "trellis_codebook": "lut_e4m3"})
    q_reordered = MoeDecodeQuery(
        **{**q_k3.__dict__, "trellis_pair_kinds": ("k2_k3", "k3_k4")}
    )

    assert q_k3.to_dict() != q_k2.to_dict()
    assert q_k3.to_dict() != q_lut.to_dict()
    assert q_k3.to_dict()["trellis_pair_kinds"] == ("k2_k3", "k3_k4")
    assert q_k3.to_dict() == q_reordered.to_dict()
    TUNING.validate_query(q_k3, None)
    TUNING.validate_query(q_k2, None)

    for bad_override, exc_type in (
        ({"trellis_bits": 0}, ValueError),
        ({"trellis_bits": True}, ValueError),
        ({"trellis_tile_config": (64, 128, 64)}, ValueError),
        ({"intermediate_hadamard": 1}, TypeError),
        ({"trellis_codebook": ""}, ValueError),
        ({"trellis_rate_granularity": ""}, ValueError),
        ({"trellis_pair_kinds": ()}, ValueError),
        ({"trellis_pair_kinds": ("",)}, ValueError),
        ({"intermediate_hadamard_blocks": (128, 0)}, ValueError),
    ):
        bad = MoeDecodeQuery(**{**base.__dict__, **bad_override})
        with pytest.raises(exc_type):
            TUNING.validate_query(bad, None)


def test_preparation_session_mixed_layer_bitrate_mul1_cuda() -> None:
    """PreparationSession must not coalesce K=3, K=2, and K=4 EXL3 mul1 layers into one obligation."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(device)
    if cc not in {(12, 0), (12, 1), (10, 3)}:
        pytest.skip(f"SM120/SM121/SM103 required, got {cc}")

    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import (
        ActivationMode,
        ActivationSpec,
        ExecutionCapacity,
        MoEGeometry,
        RoutingSpec,
        TrellisSource,
    )
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.session import _coalesce_requests

    hidden, intermediate, num_experts, top_k, m = 512, 384, 8, 2, 64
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
    gen = torch.Generator(device="cpu").manual_seed(9556)
    slots = intermediate // 32

    x = torch.randn((m, hidden), generator=gen, dtype=torch.bfloat16).to(device=device)
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), generator=gen, dtype=torch.int32
    ).to(device=device)
    topk_w = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

    def make_prep(state):
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in state.scratch.scratch_specs()
        )
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
        b = state.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=out,
            scratch=sc,
        )
        return PreparedCall(
            run=lambda: state.run(b), produce=lambda: None, output=out, owners=(sc, b)
        )

    plans_by_bits = {}
    requests = []
    for bits in (3, 2, 4):
        wp = fused_moe.plan_weights(
            source=TrellisSource(config=cfg, uniform_bits=bits),
            activation=act,
            geometry=geom,
        )
        section = (hidden // 16) * 64 * bits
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
        rate_byte = (bits << 4) | bits
        tw = fused_moe.TrellisWeights(
            codes=codes,
            rate=torch.tensor([rate_byte], dtype=torch.uint8),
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
        plans_by_bits[bits] = (plan, experts)
        requests.append(
            plan.request(
                name=f"layer_k{bits}",
                prepare_call=make_prep,
                benchmark_call=make_prep,
            )
        )

    # K=3, K=2, and K=4 must form 3 distinct coalesced obligation groups.
    groups = _coalesce_requests(requests)
    assert len(groups) == 3

    # Full PreparationSession with autotune=True compiles via workers and
    # materializes under no_compilation() without hitting an unplanned program.
    with PreparationSession(device=device, autotune=True, compile_workers=1) as session:
        session.prepare(requests)
        for bits, (plan, _) in plans_by_bits.items():
            assert plan.prepared is not None, f"K={bits} plan not materialized"
            assert plan.query.trellis_bits == bits
            assert plan.query.trellis_codebook == MUL1


@requires_sm12x
def test_w4a16_full_rotation_fc2_aliases_rotation_a_gate_and_validates_capacity() -> (
    None
):
    """Verify FC2 aliases rotation_a_gate when H > 2*I, stays graph-replay exact,
    and rejects an undersized rotation_a_gate for a larger preplanned launch."""
    from dataclasses import replace

    from b12x._lib.utils.device import get_active_sm_count
    from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    hidden, intermediate, num_experts, top_k, bits = 1024, 256, 8, 2, 3
    m = 16
    cfg = _mul1_trellis_config()
    wp = fused_moe.plan_weights(
        source=TrellisSource(config=cfg, uniform_bits=bits),
        activation=ActivationSpec(
            mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
        ),
    )
    gen = torch.Generator(device="cpu").manual_seed(20261216)
    slots = intermediate // 32
    section = (hidden // 16) * 64 * bits
    codes = torch.randint(
        0, 256, (slots, num_experts * 3 * section), generator=gen, dtype=torch.uint8
    )
    scales_h = (0.75 + 0.5 * torch.rand((num_experts, 2, hidden), generator=gen)).to(
        device=device, dtype=torch.float16
    )
    scales_i = (
        0.75 + 0.5 * torch.rand((num_experts, 3, intermediate), generator=gen)
    ).to(device=device, dtype=torch.float16)
    scales_o = (0.75 + 0.5 * torch.rand((num_experts, hidden), generator=gen)).to(
        device=device, dtype=torch.float16
    )
    tw = fused_moe.TrellisWeights(
        codes=codes,
        rate=torch.tensor([0x33], dtype=torch.uint8),
        input_scales=fused_moe.ScaleFactors(vectors=scales_h),
        intermediate_scales=fused_moe.ScaleFactors(vectors=scales_i),
        output_scales=fused_moe.ScaleFactors(vectors=scales_o),
    )
    pe = fused_moe.prepare_weights(plan=wp, weights=tw, device=device)
    sms = get_active_sm_count(device)
    prepared = replace(
        pe.representation.value,
        workspace=torch.zeros((sms * 4 + 2,), dtype=torch.int32, device=device),
    )

    buffers = make_w4a16_packed_buffers(
        prepared,
        m=m,
        topk=top_k,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    assert buffers.intermediate_cache13.numel() == m * top_k * (2 * intermediate)
    assert buffers.intermediate_cache13.numel() < m * top_k * hidden
    assert buffers.rotation_a_gate is not None
    assert buffers.rotation_a_up is not None

    x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    logits = torch.randn((m, num_experts), generator=gen, dtype=torch.float32)
    tv, ti = torch.topk(logits, k=top_k, dim=-1)
    topk_weights = torch.softmax(tv, dim=-1).to(device=device, dtype=torch.float32)
    topk_ids = ti.to(device=device, dtype=torch.int32)

    def _invoke(
        *,
        bufs=buffers,
        x_in=x,
        tw_in=topk_weights,
        ti_in=topk_ids,
        fused_launch=None,
        rot_gate=None,
        rot_up=None,
    ) -> torch.Tensor:
        return w4a16_execution.run_w4a16_moe(
            x_in,
            prepared,
            tw_in,
            ti_in,
            activation="silu",
            fast_math=True,
            intermediate_cache13=bufs.intermediate_cache13,
            intermediate_cache2=bufs.intermediate_cache2,
            output=bufs.output,
            fc1_c_tmp=bufs.fc1_c_tmp,
            fc2_c_tmp=bufs.fc2_c_tmp,
            packed_route_indices=bufs.packed_route_indices,
            block_expert_ids=bufs.block_expert_ids,
            packed_route_count=bufs.packed_route_count,
            expert_offsets=bufs.expert_offsets,
            expert_counts=bufs.expert_counts,
            intermediate_rotation_scales=prepared.intermediate_rotations,
            full_rotation=True,
            suh_gate_table=prepared.gate_suh,
            suh_up_table=prepared.up_suh,
            svh_table=prepared.down_svh,
            rotation_a_gate=bufs.rotation_a_gate if rot_gate is None else rot_gate,
            rotation_a_up=bufs.rotation_a_up if rot_up is None else rot_up,
            fused_launch=fused_launch,
            route_mode="packed",
        )

    buffers.output.fill_(float("nan"))
    eager_out = _invoke().clone()
    torch.cuda.synchronize()
    assert torch.isfinite(eager_out).all()

    # CUDA graph capture and live-input replay must stay bit-exact with eager.
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        _invoke()
    torch.cuda.current_stream(device).wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        _invoke()

    x.copy_(
        (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.05).to(
            device=device, dtype=torch.bfloat16
        )
    )
    topk_ids.copy_((topk_ids + 3) % num_experts)
    buffers.output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    graph_out = buffers.output.clone()
    buffers.output.fill_(float("nan"))
    eager_mutated = _invoke().clone()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_mutated)

    # Preplanned launch with capacity_m > m must reject an undersized rotation_a_gate.
    cap_m = 32
    cap_bufs = make_w4a16_packed_buffers(
        prepared,
        m=cap_m,
        topk=top_k,
        dtype=torch.float16,
        device=device,
        full_rotation=True,
    )
    props = torch.cuda.get_device_properties(device)
    fused_cap = compile_w4a16_fused_moe(
        size_m=cap_m,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=num_experts,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        moe_block_size=select_route_block_size_m(cap_m, top_k, num_experts),
        max_m_blocks=int(cap_bufs.block_expert_ids.numel()),
        element_dtype="fp16",
        fast_math=True,
        sms=sms,
        max_shared_mem=int(getattr(props, "shared_memory_per_block_optin", 101376)),
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        trellis_codebook=MUL1,
        force_tile_config=wp._impl.trellis_tile_config,
        intermediate_rotation=True,
        full_rotation=True,
        external_input_boundary=False,
        rotation_input_dtype="bf16",
    )
    small_rot_gate = torch.empty(
        (m, top_k * hidden), dtype=torch.float16, device=device
    )
    cap_bufs_for_m = replace(
        cap_bufs,
        output=torch.empty((m, hidden), dtype=torch.float32, device=device),
    )
    with pytest.raises(
        ValueError,
        match="rotation_a_gate is smaller than the selected W4A16 launch capacity",
    ):
        _invoke(
            bufs=cap_bufs_for_m,
            fused_launch=fused_cap,
            rot_gate=small_rot_gate,
            rot_up=cap_bufs.rotation_a_up,
        )
