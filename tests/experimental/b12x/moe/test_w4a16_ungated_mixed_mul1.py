"""Contracts and independent-reference parity tests for ungated and mixed-tier MUL1 Trellis MoE."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.w4a16.mixed_trellis import build_projection_tiered_maps
from b12x.moe._shared.trellis_codebooks import (
    MUL1,
    trellis_half_bits,
    trellis_tile_i16,
    trellis_uniform_rate_byte,
)
from b12x.moe.fused_moe import (
    ActivationMode,
    ActivationSpec,
    ExecutionCapacity,
    MoEGeometry,
    ScaleFactors,
    TrellisConfig,
    TrellisExtent,
    TrellisSource,
    TrellisWeights,
)
from b12x.preparation import PreparationSession, PreparedCall

_MUL1_MULT = np.uint64(0x83DCD12D)
_MUL1_K_INV = np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0]
_MUL1_K_BIAS = np.array([0xC931], dtype=np.uint16).view(np.float16)[0]


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _mul1_lut_fp16(device: torch.device) -> torch.Tensor:
    states = np.arange(65536, dtype=np.uint32)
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
    return torch.from_numpy(exact.astype(np.float16).copy()).to(device=device)


def _hadamard_128(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / (128.0**0.5)).to(device=device, dtype=torch.float32)


def _dequantize_mul1_matrix(
    tiles_i16: torch.Tensor,
    bits: int | float,
    suh: torch.Tensor,
    svh: torch.Tensor,
    lut: torch.Tensor,
    h128: torch.Tensor,
) -> torch.Tensor:
    """Independent reference decoding [K/16, N/16, 8*half_bits] MUL1 tiles to [N, K] FP32."""
    device = lut.device
    trellis = tiles_i16.to(device=device)
    k_tiles, n_tiles, tile_words = trellis.shape
    half_bits = trellis_half_bits(bits)
    assert tile_words == 8 * half_bits
    width = 4 * half_bits
    idx = torch.arange(256, device=device, dtype=torch.int64)
    if half_bits % 2 == 1:
        ka = half_bits // 2
        pair = idx >> 1
        end_bit = (
            torch.where((idx & 1) == 0, pair * half_bits + ka, (pair + 1) * half_bits)
            + 128 * half_bits
        )
    else:
        end_bit = (idx + 257) * (half_bits // 2)
    start_bit = end_bit - 16
    first_word = (start_bit // 32) % width
    last_word = ((end_bit - 1) // 32) % width
    shift = (end_bit - 1) // 32 * 32 + 32 - end_bit
    lanes = idx // 8
    j = idx % 8
    r = lanes % 4
    n_local = 2 * (lanes // 8) + ((lanes >> 2) & 1) + torch.where(j >= 4, 8, 0)
    k_offsets = torch.stack((2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9), dim=-1)
    k_local = k_offsets[idx, j % 4]

    words = (
        trellis.contiguous()
        .view(torch.uint16)
        .to(torch.int64)
        .reshape(k_tiles, n_tiles, width, 2)
    )
    tile_u32 = words[..., 0] | (words[..., 1] << 16)
    merged = (tile_u32[:, :, first_word] << 32) | tile_u32[:, :, last_word]
    states = (merged >> shift) & 0xFFFF
    vals = lut[states].to(torch.float32)
    blocks = torch.empty((k_tiles, n_tiles, 16, 16), dtype=torch.float32, device=device)
    blocks[:, :, k_local, n_local] = vals
    q_kn = blocks.permute(0, 2, 1, 3).reshape(k_tiles * 16, n_tiles * 16).contiguous()

    k_dim, n_dim = k_tiles * 16, n_tiles * 16
    w_kn = (q_kn.reshape(k_dim, n_dim // 128, 128) @ h128).reshape(k_dim, n_dim)
    w_kn = w_kn * svh.to(device=device, dtype=torch.float32).unsqueeze(0)
    w_nk = w_kn.transpose(0, 1).contiguous()
    w_nk = (w_nk.reshape(n_dim, k_dim // 128, 128) @ h128).reshape(n_dim, k_dim)
    return w_nk * suh.to(device=device, dtype=torch.float32).unsqueeze(0)


def _mul1_config(granularity: str = "per_expert_projection") -> TrellisConfig:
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
                "expert": {"kind": "none"},
            },
        }
    )


def test_trellis_source_tier_bits_validation() -> None:
    cfg = _mul1_config("per_expert_projection")
    src3 = TrellisSource(config=cfg, tier_bits=(3, 2.5, 2))
    assert src3.tier_bits == (2, 2.5, 3)
    with pytest.raises(ValueError):
        TrellisSource(config=cfg, tier_bits=(3.0, 2.5, 2))

    src4 = TrellisSource(config=_mul1_config("per_expert"), tier_bits=(4, 2.5, 3.5, 3))
    assert src4.tier_bits == (2.5, 3, 3.5, 4)

    with pytest.raises(ValueError, match="mutually exclusive"):
        TrellisSource(config=_mul1_config("uniform"), uniform_bits=3, tier_bits=(2, 3))

    with pytest.raises(ValueError, match="per_expert or per_expert_projection"):
        TrellisSource(config=_mul1_config("uniform"), tier_bits=(2, 3))

    with pytest.raises(ValueError, match="duplicates"):
        TrellisSource(config=cfg, tier_bits=(2.5, 2.5, 3))

    with pytest.raises(ValueError, match="2, 3, or 4"):
        TrellisSource(config=cfg, tier_bits=(2,))

    with pytest.raises(ValueError, match="2, 3, or 4"):
        TrellisSource(config=cfg, tier_bits=(2, 2.5, 3, 3.5, 4))

    mcg_cfg = TrellisConfig.from_dict(
        {
            **_mul1_config("per_expert_projection").to_dict(),
            "codebook": "mcg",
        }
    )
    with pytest.raises(ValueError):
        TrellisSource(config=mcg_cfg, tier_bits=(2, 3, 4))
    with pytest.raises(ValueError):
        TrellisSource(config=mcg_cfg, tier_bits=(2.5, 3, 4))


def test_plan_weights_mixed_mul1_clamped_relu2() -> None:
    cfg = _mul1_config("per_expert_projection")
    src = TrellisSource(
        config=cfg,
        tier_bits=(2.5, 3, 3.5, 4),
        extent=TrellisExtent(
            global_intermediate_size=4096, first_slot=0, slot_count=64
        ),
    )
    wp = fused_moe.plan_weights(
        source=src,
        activation=ActivationSpec(
            mode=ActivationMode.A16,
            nonlinearity="clamped_relu2",
            relu2_clamp_scale=16.0,
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(num_experts=512, hidden_size=768, intermediate_size=2048),
    )
    assert wp._impl.trellis_tier_bits == (2.5, 3, 3.5, 4)
    assert wp._impl.trellis_tile_config == (128, 128, 128, 128)
    assert wp._impl.trellis_codebook == MUL1


def test_projection_tiered_maps_ungated_and_four_tier_large_namespace() -> None:
    gate_tiers = [0] * 428 + [1] * 50 + [2] * 20 + [3] * 14
    down_tiers = [0] * 400 + [1] * 60 + [2] * 30 + [3] * 22
    route, desc = build_projection_tiered_maps(
        gate_tiers,
        None,
        down_tiers,
        tier_slots=(512, 512, 512, 512),
        device=torch.device("cpu"),
    )
    assert route.tolist() == list(range(512))
    rows = desc.view(3, 2048)
    assert rows[0, 427].item() == 427
    assert rows[0, 428].item() == (1 << 16) | 0
    assert rows[0, 498].item() == (3 << 16) | 0
    assert torch.all(rows[1, :512] == -1)
    assert desc._mt_projection_counts == ((428, 50, 20, 14), (0, 0, 0, 0))


def _build_synthetic_mixed_layer(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    tier_bits: tuple[int | float, ...],
    seed: int,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    slots = inter // 32
    ht = hidden // 16
    it = inter // 16
    in_sc = (0.5 + 0.5 * torch.rand((num_experts, hidden), generator=gen)).to(
        torch.float16
    )
    inter_sc = (0.5 + 0.5 * torch.rand((num_experts, 2, inter), generator=gen)).to(
        torch.float16
    )
    out_sc = (0.5 + 0.5 * torch.rand((num_experts, hidden), generator=gen)).to(
        torch.float16
    )
    rate_bytes = torch.empty((num_experts, 2), dtype=torch.uint8)
    sections = []
    raw = []
    for e in range(num_experts):
        if num_experts >= 512 and e < 420:
            b1 = tier_bits[0]
            b2 = tier_bits[0] if e < 390 else tier_bits[1 % len(tier_bits)]
        else:
            b1 = tier_bits[e % len(tier_bits)]
            b2 = tier_bits[(e + 1) % len(tier_bits)]
        rate_bytes[e, 0] = trellis_uniform_rate_byte(b1)
        rate_bytes[e, 1] = trellis_uniform_rate_byte(b2)
        t1 = trellis_tile_i16(b1)
        t2 = trellis_tile_i16(b2)
        w1 = torch.randint(
            -32768, 32767, (ht, it, t1), generator=gen, dtype=torch.int16
        )
        w2 = torch.randint(
            -32768, 32767, (it, ht, t2), generator=gen, dtype=torch.int16
        )
        s1 = (
            w1.reshape(ht, slots, 2, t1)
            .permute(1, 2, 0, 3)
            .contiguous()
            .view(torch.uint8)
            .reshape(slots, -1)
        )
        s2 = (
            w2.reshape(slots, 2, ht, t2)
            .contiguous()
            .view(torch.uint8)
            .reshape(slots, -1)
        )
        sections.extend((s1, s2))
        raw.append(
            (b1, w1, in_sc[e], inter_sc[e, 0], b2, w2, inter_sc[e, 1], out_sc[e])
        )
    codes = torch.cat(sections, dim=1).contiguous()
    return codes, rate_bytes, in_sc, inter_sc, out_sc, raw


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120 or SM121 GPU")
@pytest.mark.parametrize(
    ("num_experts", "tier_bits", "expected_layout"),
    [
        (512, (2, 2.5, 3), "trellis_mixed3"),
        (32, (2.5, 3, 3.5, 4), "trellis_mixed4"),
        (16, (2, 3), "trellis_mixed3"),
    ],
)
def test_gpu_ungated_mixed_mul1_clamped_relu2_oracle_and_cudagraph(
    num_experts: int,
    tier_bits: tuple[int | float, ...],
    expected_layout: str,
) -> None:
    device = torch.device("cuda")
    hidden, inter, top_k = 256, 256, 4
    codes, rate_bytes, in_sc, inter_sc, out_sc, raw = _build_synthetic_mixed_layer(
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        tier_bits=tier_bits,
        seed=1701 + num_experts,
    )
    src = TrellisSource(
        config=_mul1_config("per_expert_projection"),
        tier_bits=tier_bits,
        extent=TrellisExtent(
            global_intermediate_size=inter * 2,
            first_slot=0,
            slot_count=inter // 32,
        ),
    )
    wp = fused_moe.plan_weights(
        source=src,
        activation=ActivationSpec(
            mode=ActivationMode.A16,
            nonlinearity="clamped_relu2",
            relu2_clamp_scale=16.0,
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    alloc_count = 0

    def _custom_alloc(shape, *, dtype, device):
        nonlocal alloc_count
        alloc_count += 1
        return torch.empty(shape, dtype=dtype, device=device)

    pe = fused_moe.prepare_weights(
        plan=wp,
        weights=TrellisWeights(
            codes=codes,
            rate=rate_bytes,
            input_scales=ScaleFactors(vectors=in_sc),
            intermediate_scales=ScaleFactors(vectors=inter_sc),
            output_scales=ScaleFactors(vectors=out_sc),
        ),
        device=device,
        allocate=_custom_alloc,
    )
    assert alloc_count > 0
    assert pe.representation.value.weight_layout == expected_layout

    ep = fused_moe.plan_execution(
        experts=pe,
        capacity=ExecutionCapacity(max_tokens=8, top_k=top_k),
    )
    x_cap = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    w_cap = torch.full((8, top_k), 0.25, dtype=torch.float32, device=device)
    ids_cap = torch.zeros((8, top_k), dtype=torch.int32, device=device)
    out_cap = torch.empty((8, hidden), dtype=torch.bfloat16, device=device)

    def _alloc_scratch(specs):
        return {
            spec.name: torch.empty(spec.nbytes, dtype=torch.uint8, device=device)
            for spec in specs
        }

    def _make_call(state):
        scr = _alloc_scratch(state.scratch.scratch_specs())
        bnd = state.bind(
            a=x_cap,
            experts=pe,
            topk_weights=w_cap,
            topk_ids=ids_cap,
            output=out_cap,
            scratch=scr,
        )
        return PreparedCall(run=lambda: state.run(binding=bnd), produce=lambda: None)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (ep.request(name=f"mixed_mul1_{expected_layout}", prepare_call=_make_call),)
        )
        scratch = _alloc_scratch(ep.scratch_specs())

        gen = torch.Generator(device="cpu").manual_seed(99)
        m = 5
        x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.8).to(
            device=device, dtype=torch.bfloat16
        )
        ids = torch.stack(
            [
                torch.randperm(num_experts, generator=gen, dtype=torch.int32)[:top_k]
                for _ in range(m)
            ]
        ).to(device=device)
        if num_experts >= 512:
            ids[0, 0] = 350
            ids[0, 1] = 415
        ids[2, -1] = -1
        w = torch.softmax(
            torch.randn((m, top_k), generator=gen, dtype=torch.float32), dim=-1
        ).to(device=device)
        w = torch.where(ids >= 0, w, torch.zeros_like(w))

        out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        bnd = fused_moe.bind(
            a=x,
            experts=pe,
            topk_weights=w,
            topk_ids=ids,
            output=out,
            scratch=scratch,
            plan=ep,
        )

    for _buf in scratch.values():
        _buf.view(torch.uint8).fill_(0xFF)
    for attr in ("_impl", "representation", "value", "workspace"):
        pass
    ws = getattr(
        getattr(getattr(pe, "_impl", None), "representation", None), "value", None
    )
    if (
        ws is not None
        and hasattr(ws, "workspace")
        and isinstance(ws.workspace, torch.Tensor)
    ):
        ws.workspace.fill_(-1)
    elif hasattr(pe, "workspace") and isinstance(pe.workspace, torch.Tensor):
        pe.workspace.fill_(-1)
    fused_moe.run(binding=bnd)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()

    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    ref = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    needed = sorted({int(v) for v in ids.reshape(-1).tolist() if int(v) >= 0})
    deq_cache = {}
    for eid in needed:
        b1, w1_t, s1_u, s1_v, b2, w2_t, s2_u, s2_v = raw[eid]
        deq_cache[eid] = (
            _dequantize_mul1_matrix(w1_t, b1, s1_u, s1_v, lut, h128),
            _dequantize_mul1_matrix(w2_t, b2, s2_u, s2_v, lut, h128),
        )

    for row in range(m):
        acc = torch.zeros((hidden,), dtype=torch.float32, device=device)
        for col in range(top_k):
            eid = int(ids[row, col].item())
            if eid < 0:
                continue
            w1_nk, w2_nk = deq_cache[eid]
            h1 = x[row].to(torch.float32) @ w1_nk.T
            clamped = (
                (16.0 * torch.tanh(h1 / 16.0)).to(torch.bfloat16).to(torch.float32)
            )
            act = (torch.relu(clamped) ** 2).to(torch.float16).to(torch.float32)
            acc = acc + float(w[row, col].item()) * (act @ w2_nk.T)
        ref[row] = acc

    cos = F.cosine_similarity(
        out.to(torch.float32).reshape(1, -1), ref.reshape(1, -1)
    ).item()
    assert cos > 0.9999, f"cosine similarity {cos} below threshold"

    eager = out.clone()
    out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_moe.run(binding=bnd)
    for _buf in scratch.values():
        _buf.view(torch.uint8).fill_(0xFF)
    if (
        ws is not None
        and hasattr(ws, "workspace")
        and isinstance(ws.workspace, torch.Tensor)
    ):
        ws.workspace.fill_(-1)
    elif hasattr(pe, "workspace") and isinstance(pe.workspace, torch.Tensor):
        pe.workspace.fill_(-1)
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, eager)


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120 or SM121 GPU")
def test_gpu_mixed_mul1_hardware_autotuning(tmp_path) -> None:
    from dataclasses import replace
    from b12x.moe.fused_moe._tuning import DeviceIdentity, TUNING

    device = torch.device("cuda")
    num_experts, hidden, inter, top_k = 32, 256, 256, 4
    tier_bits = (2.5, 3, 3.5, 4)
    codes, rate_bytes, in_sc, inter_sc, out_sc, raw = _build_synthetic_mixed_layer(
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        tier_bits=tier_bits,
        seed=2026,
    )
    src = TrellisSource(
        config=_mul1_config("per_expert_projection"),
        tier_bits=tier_bits,
        extent=TrellisExtent(
            global_intermediate_size=inter * 2,
            first_slot=0,
            slot_count=inter // 32,
        ),
    )
    wp = fused_moe.plan_weights(
        source=src,
        activation=ActivationSpec(
            mode=ActivationMode.A16,
            nonlinearity="clamped_relu2",
            relu2_clamp_scale=16.0,
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    pe = fused_moe.prepare_weights(
        plan=wp,
        weights=TrellisWeights(
            codes=codes,
            rate=rate_bytes,
            input_scales=ScaleFactors(vectors=in_sc),
            intermediate_scales=ScaleFactors(vectors=inter_sc),
            output_scales=ScaleFactors(vectors=out_sc),
        ),
        device=device,
    )
    ep = fused_moe.plan_execution(
        experts=pe,
        capacity=ExecutionCapacity(max_tokens=8, top_k=top_k),
    )
    query = replace(ep.query, autotune_effort="default")
    props = torch.cuda.get_device_properties(device)
    dev_id = DeviceIdentity(
        "nvidia",
        (props.major, props.minor),
        props.multi_processor_count,
        props.name,
    )
    configs = tuple(cand[-1] for cand in TUNING.choices(query, dev_id))
    assert len(configs) > 1, (
        f"Expected multiple autotune candidates for mixed EXL3, got {len(configs)}"
    )
    distinct_tiles = {
        c.w4a16_tile_config for c in configs if c.w4a16_tile_config is not None
    }
    assert (128, 128, 128, 128) in distinct_tiles
    assert (128, 128, 64, 256) in distinct_tiles
    x_cap = torch.randn((8, hidden), dtype=torch.bfloat16, device=device)
    w_cap = torch.full((8, top_k), 0.25, dtype=torch.float32, device=device)
    ids_cap = torch.arange(32, dtype=torch.int32, device=device).reshape(8, top_k)
    out_cap = torch.empty((8, hidden), dtype=torch.bfloat16, device=device)

    def _alloc_scratch(specs):
        return {
            spec.name: torch.empty(spec.nbytes, dtype=torch.uint8, device=device)
            for spec in specs
        }

    def _make_call(state):
        scr = _alloc_scratch(state.scratch.scratch_specs())
        bnd = state.bind(
            a=x_cap,
            experts=pe,
            topk_weights=w_cap,
            topk_ids=ids_cap,
            output=out_cap,
            scratch=scr,
        )
        return PreparedCall(run=lambda: state.run(binding=bnd), produce=lambda: None)

    with PreparationSession(
        device=device, autotune=True, cache_dir=tmp_path, compile_workers=2
    ) as sess:
        sess.prepare(
            (
                ep.request(
                    name="mixed_mul1_autotuned",
                    prepare_call=_make_call,
                    benchmark_call=_make_call,
                ),
            )
        )
        assert ep.selection.source == "tuned"
        scratch = _alloc_scratch(ep.scratch_specs())
        m = 6
        gen = torch.Generator(device="cpu").manual_seed(77)
        x = (torch.randn((m, hidden), generator=gen, dtype=torch.float32) * 0.7).to(
            device=device, dtype=torch.bfloat16
        )
        ids = torch.stack(
            [
                torch.randperm(num_experts, generator=gen, dtype=torch.int32)[:top_k]
                for _ in range(m)
            ]
        ).to(device=device)
        w = torch.softmax(
            torch.randn((m, top_k), generator=gen, dtype=torch.float32), dim=-1
        ).to(device=device)
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
        bnd = fused_moe.bind(
            a=x,
            experts=pe,
            topk_weights=w,
            topk_ids=ids,
            output=out,
            scratch=scratch,
            plan=ep,
        )

    fused_moe.run(binding=bnd)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()

    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    ref = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    for row in range(m):
        acc = torch.zeros((hidden,), dtype=torch.float32, device=device)
        for col in range(top_k):
            eid = int(ids[row, col].item())
            b1, w1_t, s1_u, s1_v, b2, w2_t, s2_u, s2_v = raw[eid]
            w1_nk = _dequantize_mul1_matrix(w1_t, b1, s1_u, s1_v, lut, h128)
            w2_nk = _dequantize_mul1_matrix(w2_t, b2, s2_u, s2_v, lut, h128)
            h1 = x[row].to(torch.float32) @ w1_nk.T
            clamped = (
                (16.0 * torch.tanh(h1 / 16.0)).to(torch.bfloat16).to(torch.float32)
            )
            act = (torch.relu(clamped) ** 2).to(torch.float16).to(torch.float32)
            acc = acc + float(w[row, col].item()) * (act @ w2_nk.T)
        ref[row] = acc

    cos = F.cosine_similarity(
        out.to(torch.float32).reshape(1, -1), ref.reshape(1, -1)
    ).item()
    assert cos > 0.9999, f"Autotuned mixed MUL1 cosine similarity {cos} below threshold"
