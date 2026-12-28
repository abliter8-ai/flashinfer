"""Comprehensive numerical parity, multi-GPU, CSF, epilogue & CUDA-graph tests for W4A8 decode."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
from b12x.decode import (
    DecodeLayerQuery,
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    W4A8DecodeFfnKernel,
    W4A8DecodeLayerKernel,
    compile_w4a8_decode_layer,
    configure_l2_persistence,
    decode_channel_sentinel_params,
    init_w4a8_decode_scratch,
    mhc_fn_sinkhorn_reference,
    mhc_post_contract_norm_reference,
    plan_decode_layer,
    run_w4a8_decode_layer,
    tile_ar_bank_geometry,
)
from b12x.decode._tile_ar import resolve_tile_ar_transport
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    get_compiled_w4a8_weight_pack,
    repack_w4a8_weights,
)
from b12x.moe.fused_moe._impl import (
    _e8m0_scale_to_w4a8_n64_sfb_inplace,
    _logical_weight_to_w4a8_n64_inplace,
)
from b12x.preparation import PreparationSession, PreparedCall, prepare_default


# ---------------------------------------------------------------------------
# Reference FP4/MXFP8 quantization & exact FP32 decode layer reference
# ---------------------------------------------------------------------------

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _quantize_mxfp8_linear_weight(
    w_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] FP32 weight -> (w_e4m3_u8 [N, K], sf_mma_u8, deq_f32 [N, K])."""
    n, k = w_f32.shape
    device = w_f32.device
    blocks = w_f32.reshape(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # Power-of-two UE8M0 ceiling of amax / 448.0.
    req = (amax / 448.0).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(req)).to(torch.int32).clamp(-126, 127)
    sf_byte = torch.where(amax == 0, torch.full_like(exp, 127), exp + 127).to(
        torch.uint8
    )
    scale = torch.pow(2.0, (sf_byte.to(torch.int32) - 127).to(torch.float32))
    q_f8 = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq = (q_f8.to(torch.float32) * scale.unsqueeze(-1)).reshape(n, k)

    # CUTLASS 128x4 swizzled scale factor layout matching _f8_128x4_offset!
    n_pad = ((n + 127) // 128) * 128
    k_g = k // 32
    k_pad = ((k_g + 3) // 4) * 4
    sf_pad = torch.full((n_pad, k_pad), 127, dtype=torch.uint8, device=device)
    sf_pad[:n, :k_g] = sf_byte
    # Reshape [n_pad//128, 4 (row32), 32 (lane), k_pad//4, 4] -> [n_pad//128, k_pad//4, 32, 4, 4]
    sf_swiz = (
        sf_pad.reshape(n_pad // 128, 4, 32, k_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )
    return q_f8.view(torch.uint8).reshape(n, k).contiguous(), sf_swiz, deq


def _make_mxfp4_weights(
    e: int,
    n: int,
    k: int,
    *,
    device: torch.device,
    seed: int,
    weight_pack: str,
    n64_tail: bool,
    group_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create random MXFP4 weights, repack for W4A8, and return (w_rp, w_sfb, w_sf_logical, deq_f32)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    nib_lo = torch.randint(
        0, 16, (e, n, k // 2), generator=gen, device=device, dtype=torch.uint8
    )
    nib_hi = torch.randint(
        0, 16, (e, n, k // 2), generator=gen, device=device, dtype=torch.uint8
    )
    w_fp4 = (nib_lo | (nib_hi << 4)).contiguous()
    # Keep UE8M0 exponents moderate (120..124 => 2^-7..2^-3) so products stay well-scaled.
    w_sf = torch.randint(
        120, 125, (e, n, k // 32), generator=gen, device=device, dtype=torch.uint8
    )

    lut = _E2M1_LUT.to(device)
    v_lo = lut[nib_lo.to(torch.int64)]
    v_hi = lut[nib_hi.to(torch.int64)]
    vals = torch.stack((v_lo, v_hi), dim=-1).reshape(e, n, k // 32, 32)
    sc = torch.pow(2.0, (w_sf.to(torch.int32) - 127).to(torch.float32)).unsqueeze(-1)
    deq = (vals * sc).reshape(e, n, k)

    if n64_tail:
        w_rp = _logical_weight_to_w4a8_n64_inplace(
            w_fp4.clone(),
            size_k=k,
            size_n=n,
            group_rows=group_rows,
            weight_pack=weight_pack,
        )
        w_sfb = _e8m0_scale_to_w4a8_n64_sfb_inplace(
            w_sf.clone(),
            weight_E=e,
            rows=n,
            k_dim=k,
            group_rows=group_rows,
        )
    else:
        w_rp, w_sfb = repack_w4a8_weights(w_fp4, w_sf, weight_pack=weight_pack)
    return w_rp, w_sfb, w_sf, deq


def _pack_csf_inline_1bit(
    w_sf_logical: torch.Tensor,
    *,
    sections: int,
    device: torch.device,
) -> torch.Tensor:
    """Pack logical UE8M0 grid [E, N_total, K/32] into CsfInlineReader 1-bit layout."""
    from b12x._lib.quant.csf_blocks import build_compact_1bit_plane_payload

    e, n_total, cols = w_sf_logical.shape
    sec_rows = n_total // sections
    # Build per-expert compact 1-bit CSF payload using b12x's exact packer.
    sf_np = w_sf_logical.cpu().numpy()
    # Check if b12x exposes a direct packer; otherwise use CsfBlockPlane via export_csf_blocks.
    raise NotImplementedError("handled via _build_csf_inline_tensor")


def _encode_csf_inline_scales_from_grid(
    w_sf_logical: torch.Tensor,
    *,
    sections: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode [E, sections*rows, cols] uint8 scales into CsfInlineReader's native GPU byte buffer."""
    from b12x._lib.quant.csf_blocks import upload_csf_block_payload
    from b12x.loader._csf_blocks import export_csf_blocks

    e, n_total, cols = w_sf_logical.shape
    sec_rows = n_total // sections
    sf_np = w_sf_logical.cpu().numpy()
    planes = []
    for ei in range(e):
        grid = sf_np[ei]  # [n_total, cols]
        bases = np.minimum(grid.min(axis=1), 254).astype(np.uint8)
        diff = grid.astype(np.int32) - bases[:, None].astype(np.int32)
        codes_bin = (diff == 1).astype(np.uint8)
        code_bytes = (cols + 7) // 8
        packed_codes = np.zeros((n_total, code_bytes), dtype=np.uint8)
        for c in range(cols):
            packed_codes[:, c // 8] |= codes_bin[:, c] << (c % 8)
        fixed = np.concatenate(
            [
                bases.reshape(n_total // 16, 16),
                packed_codes.reshape(n_total // 16, 16 * code_bytes),
            ],
            axis=1,
        ).astype(np.uint8)
        exc_mask = (diff != 0) & (diff != 1)
        rr, cc = np.nonzero(exc_mask)
        pos = (rr * cols + cc).astype(np.uint32)
        vals = grid[rr, cc].astype(np.uint32)
        exceptions = (pos | (vals << np.uint32(24))).astype("<u4")
        planes.append(
            export_csf_blocks(
                fixed,
                exceptions,
                rows=n_total,
                columns=cols,
                quantization="mxfp4",
            )
        )
    payload = upload_csf_block_payload(
        tuple(planes),
        device,
        native_codes=True,
        group_record_bytes=3,
        destination=3,
        group_rows=sec_rows if sections > 1 else None,
    )
    return payload.storage


def _inv_rope_ref(
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    local_groups: int,
    group_width: int,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
) -> torch.Tensor:
    """Exact FP32 inverse-RoPE reference matching _wo_router.py."""
    m = attn_out.shape[0]
    heads_per_group = group_width // head_dim
    x = (
        attn_out.to(torch.float32)
        .reshape(m, local_groups, heads_per_group, head_dim)
        .clone()
    )
    half = rope_dim // 2
    cs = cos_sin[positions]  # [M, rope_dim]
    cos_v = cs[:, :half].reshape(m, 1, 1, half)
    sin_v = cs[:, half : 2 * half].reshape(m, 1, 1, half)
    x_rope = x[..., nope_dim:]
    x0 = x_rope[..., 0::2]
    x1 = x_rope[..., 1::2]
    # Inverse rotation (+sin on x0, -sin on x1)!
    y0 = x0 * cos_v + x1 * sin_v
    y1 = x1 * cos_v - x0 * sin_v
    out = x.clone()
    out[..., nope_dim::2] = y0
    out[..., nope_dim + 1 :: 2] = y1
    return (
        out.to(torch.bfloat16).to(torch.float32).reshape(m, local_groups, group_width)
    )


def _router_topk_ref(
    y_norm: torch.Tensor,
    router_w: torch.Tensor,
    *,
    top_k: int,
    score_func: str,
    renormalize: bool,
    routed_scaling_factor: float,
    correction_bias: torch.Tensor | None = None,
    image_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 Router GEMV + Top-K reference matching _wo_router.py."""
    logits = y_norm.to(torch.float32) @ router_w.to(torch.float32).T
    if score_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif score_func == "softmax":
        scores = torch.softmax(logits, dim=-1)
    elif score_func == "sqrtsoftplus":
        scores = torch.sqrt(torch.nn.functional.softplus(logits) + 1e-6)
    else:
        raise ValueError(score_func)

    keys = scores.clone()
    if correction_bias is not None:
        cb = correction_bias.to(torch.float32).unsqueeze(0)
        if image_bias is not None and image_mask is not None:
            ib = image_bias.to(torch.float32).unsqueeze(0)
            is_img = (image_mask != 0).unsqueeze(-1)
            keys = keys + torch.where(is_img, ib, cb)
        else:
            keys = keys + cb

    m, e = scores.shape
    topk_ids = torch.full((m, top_k), -1, dtype=torch.int32, device=y_norm.device)
    topk_w = torch.zeros((m, top_k), dtype=torch.float32, device=y_norm.device)
    valid_m = int(num_valid_tokens.item()) if num_valid_tokens is not None else m
    for r in range(min(m, valid_m)):
        # Match descending-ID tie-break via stable sort on (-key, -id).
        order = sorted(
            range(e), key=lambda idx: (float(keys[r, idx].item()), idx), reverse=True
        )
        chosen = order[:top_k]
        ids_r = torch.tensor(chosen, dtype=torch.int32, device=y_norm.device)
        if score_func == "softmax":
            sel_logits = logits[r, ids_r.to(torch.int64)]
            w_r = torch.softmax(sel_logits, dim=-1) if renormalize else sel_logits
        else:
            w_r = scores[r, ids_r.to(torch.int64)]
            if renormalize and (top_k > 1 or score_func == "sigmoid"):
                w_r = w_r / (w_r.sum() + 1e-20)
        w_r = w_r * routed_scaling_factor
        topk_ids[r] = ids_r
        topk_w[r] = w_r
    return topk_ids, topk_w


def _quantize_mxfp8_activations_ref(x: torch.Tensor) -> torch.Tensor:
    """Exact MXFP8 (E4M3 + UE8M0 power-of-two per K32) dequantized FP32 reference."""
    orig_shape = x.shape
    blocks = x.to(torch.float32).reshape(-1, 32)
    amax = blocks.abs().amax(dim=-1)
    req = (amax / 448.0).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(req)).to(torch.int32).clamp(-126, 127)
    sf_byte = torch.where(amax == 0, torch.full_like(exp, 127), exp + 127)
    scale = torch.pow(2.0, (sf_byte - 127).to(torch.float32)).unsqueeze(-1)
    q_f8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q_f8.to(torch.float32) * scale).reshape(orig_shape)


def _full_layer_fp32_reference(
    *,
    attn_outs_all: list[torch.Tensor],
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_deq_all: list[torch.Tensor],
    wo_b_deq_all: list[torch.Tensor],
    active_wo_groups_all: list[int],
    resid_in: torch.Tensor,
    attn_fn: torch.Tensor,
    attn_scale: torch.Tensor,
    attn_bias: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    token_scale: torch.Tensor | None,
    ffn_fn: torch.Tensor | None,
    ffn_scale: torch.Tensor | None,
    ffn_bias: torch.Tensor | None,
    ffn_post_in: torch.Tensor | None,
    ffn_comb_in: torch.Tensor | None,
    next_norm_w: torch.Tensor | None,
    router_w: torch.Tensor,
    correction_bias: torch.Tensor | None,
    image_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    w13_deq_all: list[torch.Tensor],
    alpha13: torch.Tensor,
    w2_deq_all: list[torch.Tensor],
    alpha2: torch.Tensor,
    sh_gu_deq_all: list[torch.Tensor] | None,
    sh_down_deq_all: list[torch.Tensor] | None,
    hidden_size: int,
    local_groups: int,
    rank_dim: int,
    group_width: int,
    top_k: int,
    score_func: str,
    renormalize: bool,
    routed_scaling_factor: float,
    epilogue_mode: int,
    run_ffn_fn: bool,
    write_stream_mean: bool,
    fuse_inv_rope: bool,
    ffn_only: bool,
    max_tokens: int | None = None,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
) -> dict[str, torch.Tensor | None]:
    """Exact end-to-end FP32 reference for TP1/TP2/TP3/TP4 W4A8 decode layer."""
    world_size = len(w13_deq_all)
    m = resid_in.shape[0]
    cap = m if max_tokens is None else int(max_tokens)
    device = resid_in.device

    if not ffn_only:
        # Phase 0+1: invRoPE + WO-A + WO-B per rank -> exact sum across ranks.
        wo_sum = torch.zeros((m, hidden_size), dtype=torch.float32, device=device)
        for r in range(world_size):
            ag = active_wo_groups_all[r]
            ao = attn_outs_all[r]
            if fuse_inv_rope:
                ao_rot = _inv_rope_ref(
                    ao,
                    positions,
                    cos_sin,
                    local_groups=local_groups,
                    group_width=group_width,
                    head_dim=head_dim,
                    nope_dim=nope_dim,
                    rope_dim=rope_dim,
                )
            else:
                ao_rot = ao.to(torch.float32).reshape(m, local_groups, group_width)
            wo_tmp = torch.zeros(
                (m, local_groups, rank_dim), dtype=torch.float32, device=device
            )
            use_mxfp8_wo_a_ref = (
                (cap > 16)
                and (rank_dim % 32 == 0)
                and (group_width % 256 == 0)
                and (cap <= 128)
            )
            use_mxfp8_wo_b_ref = (rank_dim % 128 == 0) and (group_width % 128 == 0)
            for g in range(ag):
                ao_g = (
                    _quantize_mxfp8_activations_ref(ao_rot[:, g, :])
                    if use_mxfp8_wo_a_ref
                    else ao_rot[:, g, :]
                )
                wo_g = ao_g @ wo_a_deq_all[r][g].T
                wo_tmp[:, g, :] = (
                    _quantize_mxfp8_activations_ref(wo_g)
                    if use_mxfp8_wo_b_ref
                    else wo_g.to(torch.bfloat16).to(torch.float32)
                )
            k_eff = ag * rank_dim
            wo_b_local = (
                (wo_tmp.reshape(m, -1)[:, :k_eff] @ wo_b_deq_all[r][:, :k_eff].T)
                .to(torch.bfloat16)
                .to(torch.float32)
            )
            wo_sum = wo_sum + wo_b_local
        wo_ar = wo_sum.to(torch.bfloat16)

        attn_pre, attn_post, attn_comb = mhc_fn_sinkhorn_reference(
            resid_in, attn_fn, attn_scale, attn_bias
        )
        attn_ref = mhc_post_contract_norm_reference(
            wo_ar,
            resid_in,
            attn_post,
            attn_comb,
            attn_pre,
            ffn_norm_w,
            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
            token_scale=token_scale,
        )
        resid_mid = attn_ref["resid_out"]
        y_ffn_norm = attn_ref["y_norm"]
    else:
        resid_mid = resid_in
        y_ffn_norm = attn_outs_all[0]

    # Phase 2: Router + Top-K + Stage B1 (ffn.fn).
    topk_ids, topk_w = _router_topk_ref(
        y_ffn_norm,
        router_w,
        top_k=top_k,
        score_func=score_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        correction_bias=correction_bias,
        image_bias=image_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
    )
    if run_ffn_fn:
        next_pre, ffn_post, ffn_comb = mhc_fn_sinkhorn_reference(
            resid_mid, ffn_fn, ffn_scale, ffn_bias
        )
    else:
        next_pre = None
        ffn_post = ffn_post_in
        ffn_comb = ffn_comb_in

    # Phase 3+4: Routed MoE + Shared Expert per rank -> exact sum across ranks.
    mlp_sum = torch.zeros((m, hidden_size), dtype=torch.float32, device=device)
    y_f32 = y_ffn_norm.to(torch.float32)
    y_q_f32 = _quantize_mxfp8_activations_ref(y_ffn_norm)
    for r in range(world_size):
        local_mlp = torch.zeros((m, hidden_size), dtype=torch.float32, device=device)
        if sh_gu_deq_all is not None and sh_down_deq_all is not None:
            i_sh = sh_down_deq_all[r].shape[1]
            use_mxfp8_sh_ref = i_sh % 32 == 0
            sh_in = y_q_f32 if use_mxfp8_sh_ref else y_f32
            sh_gu = sh_in @ sh_gu_deq_all[r].T  # [M, 2 * i_sh] (gate first, up second!)
            sh_gate = sh_gu[:, :i_sh]
            sh_up = sh_gu[:, i_sh:]
            sh_act_f32 = sh_gate * torch.sigmoid(sh_gate) * sh_up
            sh_act = (
                _quantize_mxfp8_activations_ref(sh_act_f32)
                if use_mxfp8_sh_ref
                else sh_act_f32.to(torch.bfloat16).to(torch.float32)
            )
            local_mlp = local_mlp + (sh_act @ sh_down_deq_all[r].T).to(
                torch.bfloat16
            ).to(torch.float32)

        inter_local = w2_deq_all[r].shape[2]
        for tok in range(m):
            for k_idx in range(top_k):
                eid = int(topk_ids[tok, k_idx].item())
                wk = float(topk_w[tok, k_idx].item())
                if eid < 0 or wk == 0.0:
                    continue
                # w13 layout: [0..inter_local) = up, [inter_local..2*inter_local) = gate!
                a1 = float(alpha13[eid].item())
                a2 = float(alpha2[eid].item())
                up_v = (
                    (a1 * (y_q_f32[tok] @ w13_deq_all[r][eid, :inter_local].T))
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
                gate_v = (
                    (a1 * (y_q_f32[tok] @ w13_deq_all[r][eid, inter_local:].T))
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
                act = (gate_v * torch.sigmoid(gate_v) * up_v).to(torch.bfloat16)
                act_q = _quantize_mxfp8_activations_ref(act)
                fc2 = (
                    (a2 * (act_q @ w2_deq_all[r][eid].T))
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
                local_mlp[tok] = local_mlp[tok] + wk * fc2
        mlp_sum = mlp_sum + local_mlp.to(torch.bfloat16).to(torch.float32)
    mlp_ar = mlp_sum.to(torch.bfloat16)

    ffn_ref = mhc_post_contract_norm_reference(
        mlp_ar,
        resid_mid,
        ffn_post,
        ffn_comb,
        next_pre,
        next_norm_w,
        epilogue_mode=epilogue_mode,
        write_stream_mean=write_stream_mean,
    )
    return {
        "resid_out": ffn_ref["resid_out"],
        "next_y_norm": ffn_ref["y_norm"],
        "next_pre_mix": next_pre,
        "stream_mean": ffn_ref["stream_mean"],
        "head_hidden": ffn_ref["head_hidden"],
    }


def _assert_close_cos(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    label: str,
    min_cos: float = 0.9999,
    max_rel_l2: float | None = None,
):
    a = actual.to(torch.float32).reshape(-1)
    b = ref.to(torch.float32).reshape(-1)
    assert torch.isfinite(a).all(), f"{label}: non-finite values detected"
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    max_diff = (a - b).abs().max().item()
    rel_l2 = (a - b).norm().item() / max(b.norm().item(), 1e-6)
    if max_rel_l2 is None:
        max_rel_l2 = max(0.02, 2.5 * ((2.0 * max(1.0 - min_cos, 0.0)) ** 0.5))
    assert cos >= min_cos and rel_l2 <= max_rel_l2, (
        f"{label}: cosine={cos:.6f} (min={min_cos}), rel_l2={rel_l2:.5f} "
        f"(max={max_rel_l2:.5f}, max_diff={max_diff:.5f})"
    )


def _build_synthetic_layer_inputs(
    *,
    rank: int,
    world_size: int,
    m: int,
    hidden_size: int,
    inter_local: int,
    experts: int,
    top_k: int,
    local_groups: int,
    rank_dim: int,
    group_width: int,
    shared_inter: int,
    weight_pack: str,
    csf_inline: bool,
    device: torch.device,
    has_token_scale: bool = False,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    active_wo_groups: int | None = None,
):
    """Build deterministic shared + rank-sharded inputs & weights across ranks."""
    n64_tail = (inter_local % 128) == 64
    g_shared = torch.Generator(device=device)
    g_shared.manual_seed(4242)
    g_rank = torch.Generator(device=device)
    g_rank.manual_seed(9001 + rank * 131)

    # Shared tensors (bit-identical across ranks via g_shared)
    resid_in = (
        torch.randn((m, 4, hidden_size), generator=g_shared, device=device) * 0.25
    ).to(torch.bfloat16)
    positions = torch.randint(
        0, 64, (m,), generator=g_shared, device=device, dtype=torch.int64
    )
    cos_sin = (
        torch.randn((128, 64), generator=g_shared, device=device, dtype=torch.float32)
        * 0.5
    )
    attn_fn = (
        torch.randn((24, 4 * hidden_size), generator=g_shared, device=device) * 0.05
    )
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = (
        torch.randn((24,), generator=g_shared, device=device, dtype=torch.float32) * 0.1
    )
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=g_shared, device=device) * 0.1
    ).to(torch.bfloat16)
    ffn_fn = (
        torch.randn((24, 4 * hidden_size), generator=g_shared, device=device) * 0.05
    )
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = (
        torch.randn((24,), generator=g_shared, device=device, dtype=torch.float32) * 0.1
    )
    ffn_post_in = (
        torch.rand((m, 4), generator=g_shared, device=device, dtype=torch.float32) + 0.5
    )
    ffn_comb_in = (
        torch.eye(4, device=device, dtype=torch.float32)
        .reshape(1, 16)
        .expand(m, 16)
        .contiguous()
    )
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=g_shared, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=g_shared, device=device) * 0.05
    ).to(torch.bfloat16)
    correction_bias = (
        torch.randn((experts,), generator=g_shared, device=device, dtype=torch.float32)
        * 0.05
    )
    image_bias = (
        torch.randn((experts,), generator=g_shared, device=device, dtype=torch.float32)
        * 0.05
        if has_image_bias
        else None
    )
    image_mask = (
        (torch.arange(m, device=device) % 2 == 1).to(torch.uint8)
        if has_image_bias
        else None
    )
    num_valid_tokens = (
        torch.tensor([max(1, m - 1)], dtype=torch.int32, device=device)
        if has_valid_tokens
        else None
    )
    token_scale = (
        (0.5 + torch.rand((m,), generator=g_shared, device=device, dtype=torch.float32))
        if has_token_scale
        else None
    )
    alpha13 = torch.full((experts,), 1.0, dtype=torch.float32, device=device)
    alpha2 = torch.full((experts,), 1.0, dtype=torch.float32, device=device)

    # Rank-sharded tensors
    attn_out = (
        torch.randn((m, local_groups * group_width), generator=g_rank, device=device)
        * 0.25
    ).to(torch.bfloat16)
    # If active_wo_groups < local_groups (TP3 Rank 2 pad skip), fill padded group with NaN/garbage
    # to PROVE the kernel truly skips padded groups and never reads them!
    eff_ag = local_groups if active_wo_groups is None else active_wo_groups
    wo_a_w_list, wo_a_s_list, wo_a_deq_list = [], [], []
    for g in range(local_groups):
        w_f = (
            torch.randn((rank_dim, group_width), generator=g_rank, device=device) * 0.05
        )
        if g >= eff_ag:
            w_f.fill_(100.0)  # Deliberate poison: if read, output explodes!
        qw, sw, dq = _quantize_mxfp8_linear_weight(w_f)
        wo_a_w_list.append(qw)
        wo_a_s_list.append(sw)
        wo_a_deq_list.append(dq)
    wo_a_w = torch.stack(wo_a_w_list, dim=0).contiguous()
    wo_a_s = torch.stack(wo_a_s_list, dim=0).contiguous()
    wo_a_deq = torch.stack(wo_a_deq_list, dim=0).contiguous()

    wo_b_f = (
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=g_rank, device=device
        )
        * 0.05
    )
    if eff_ag < local_groups:
        wo_b_f[:, eff_ag * rank_dim :].fill_(
            100.0
        )  # Deliberate poison on padded K slice!
    wo_b_w, wo_b_s, wo_b_deq = _quantize_mxfp8_linear_weight(wo_b_f)

    # W4A8 MoE weights
    w13_rp, w13_sfb_dense, w13_sf_log, w13_deq = _make_mxfp4_weights(
        experts,
        2 * inter_local,
        hidden_size,
        device=device,
        seed=5000 + rank * 37,
        weight_pack=weight_pack,
        n64_tail=n64_tail,
        group_rows=inter_local if n64_tail else None,
    )
    w2_rp, w2_sfb_dense, w2_sf_log, w2_deq = _make_mxfp4_weights(
        experts,
        hidden_size,
        inter_local,
        device=device,
        seed=6000 + rank * 37,
        weight_pack=weight_pack,
        n64_tail=n64_tail,
        group_rows=hidden_size if n64_tail else None,
    )
    if csf_inline:
        w13_sfb = _encode_csf_inline_scales_from_grid(
            w13_sf_log, sections=2, device=device
        )
        w2_sfb = _encode_csf_inline_scales_from_grid(
            w2_sf_log, sections=1, device=device
        )
    else:
        w13_sfb = w13_sfb_dense
        w2_sfb = w2_sfb_dense

    sh_gu_w = sh_gu_s = sh_gu_deq = sh_down_w = sh_down_s = sh_down_deq = None
    if shared_inter > 0:
        sh_gu_f = (
            torch.randn(
                (2 * shared_inter, hidden_size), generator=g_rank, device=device
            )
            * 0.04
        )
        sh_gu_w, sh_gu_s, sh_gu_deq = _quantize_mxfp8_linear_weight(sh_gu_f)
        sh_down_f = (
            torch.randn((hidden_size, shared_inter), generator=g_rank, device=device)
            * 0.04
        )
        sh_down_w, sh_down_s, sh_down_deq = _quantize_mxfp8_linear_weight(sh_down_f)

    return dict(
        attn_out=attn_out,
        positions=positions,
        cos_sin=cos_sin,
        wo_a_w=wo_a_w,
        wo_a_s=wo_a_s,
        wo_a_deq=wo_a_deq,
        wo_b_w=wo_b_w,
        wo_b_s=wo_b_s,
        wo_b_deq=wo_b_deq,
        resid_in=resid_in,
        attn_fn=attn_fn,
        attn_scale=attn_scale,
        attn_bias=attn_bias,
        ffn_norm_w=ffn_norm_w,
        token_scale=token_scale,
        ffn_fn=ffn_fn,
        ffn_scale=ffn_scale,
        ffn_bias=ffn_bias,
        ffn_post_in=ffn_post_in,
        ffn_comb_in=ffn_comb_in,
        next_norm_w=next_norm_w,
        router_w=router_w,
        correction_bias=correction_bias,
        image_bias=image_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        w13_rp=w13_rp,
        w13_sfb=w13_sfb,
        alpha13=alpha13,
        w13_deq=w13_deq,
        w2_rp=w2_rp,
        w2_sfb=w2_sfb,
        alpha2=alpha2,
        w2_deq=w2_deq,
        sh_gu_w=sh_gu_w,
        sh_gu_s=sh_gu_s,
        sh_gu_deq=sh_gu_deq,
        sh_down_w=sh_down_w,
        sh_down_s=sh_down_s,
        sh_down_deq=sh_down_deq,
    )


# ---------------------------------------------------------------------------
# Single-GPU (TP1) comprehensive feature, epilogue, CSF, Draft & Preparation tests
# ---------------------------------------------------------------------------


def _require_sm120(min_gpus: int = 1) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < min_gpus
        or torch.cuda.get_device_capability(0)[0] != 12
    ):
        pytest.skip(f"need >= {min_gpus} SM120/SM121 CUDA GPUs")


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32])
@pytest.mark.parametrize(
    "weight_pack", [W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT, W4A8_WEIGHT_PACK_STANDARD]
)
def test_w4a8_decode_tp1_full_layer_regimes(m: int, weight_pack: str):
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    hidden_size = 5120
    inter_local = 768  # N256 path
    experts = 64
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    shared_inter = 256
    max_tokens = 16 if m <= 16 else 64

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=weight_pack,
        csf_inline=False,
        device=device,
        has_token_scale=True,
    )
    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        weight_pack=weight_pack,
        has_token_scale=True,
        write_stream_mean=True,
        score_func="sigmoid",
    )
    assert get_compiled_w4a8_weight_pack(runner) == weight_pack
    assert runner.measured_blocks_per_sm is None or runner.measured_blocks_per_sm >= 1

    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    configure_l2_persistence(scratch)

    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    n_pad = ((m + 127) // 128) * 128
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    next_y_sf_mma = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
    stream_mean = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    runner(
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        token_scale=d["token_scale"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        sh_gu_w=d["sh_gu_w"],
        sh_gu_s=d["sh_gu_s"],
        sh_down_w=d["sh_down_w"],
        sh_down_s=d["sh_down_s"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
        stream_mean=stream_mean,
    )
    torch.cuda.synchronize(device)

    ref = _full_layer_fp32_reference(
        attn_outs_all=[d["attn_out"]],
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_deq_all=[d["wo_a_deq"]],
        wo_b_deq_all=[d["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=d["resid_in"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        token_scale=d["token_scale"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        ffn_post_in=None,
        ffn_comb_in=None,
        next_norm_w=d["next_norm_w"],
        router_w=d["router_w"],
        correction_bias=d["correction_bias"],
        image_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_deq_all=[d["w13_deq"]],
        alpha13=d["alpha13"],
        w2_deq_all=[d["w2_deq"]],
        alpha2=d["alpha2"],
        sh_gu_deq_all=[d["sh_gu_deq"]],
        sh_down_deq_all=[d["sh_down_deq"]],
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn=True,
        write_stream_mean=True,
        fuse_inv_rope=True,
        ffn_only=False,
        max_tokens=max_tokens,
    )
    _assert_close_cos(
        resid_out, ref["resid_out"], label=f"TP1 M={m} {weight_pack} resid_out"
    )
    _assert_close_cos(
        next_y_norm, ref["next_y_norm"], label=f"TP1 M={m} {weight_pack} next_y_norm"
    )
    _assert_close_cos(
        next_pre_mix, ref["next_pre_mix"], label=f"TP1 M={m} {weight_pack} next_pre_mix"
    )
    _assert_close_cos(
        stream_mean, ref["stream_mean"], label=f"TP1 M={m} {weight_pack} stream_mean"
    )


@pytest.mark.parametrize(
    "epilogue_mode,run_ffn_fn,write_stream_mean,inter_local,csf_inline,ffn_only,experts,top_k,score_func",
    [
        # TP4 I_local=576 (n64_tail!) dense + POST_ONLY (pre-Engram L0/L13)
        (EPILOGUE_POST_ONLY, False, True, 576, False, False, 64, 6, "sigmoid"),
        # TP4 I_local=576 (n64_tail!) inline 1-bit CSF + COLLAPSE_FINAL_NORM (L39)
        (
            EPILOGUE_COLLAPSE_FINAL_NORM,
            False,
            False,
            576,
            True,
            False,
            32,
            6,
            "sqrtsoftplus",
        ),
        # DSpark Draft (E=128, k=3) COLLAPSE_FINAL_NORM_WITH_UNNORMED (Draft D2)
        (
            EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
            False,
            False,
            576,
            False,
            False,
            128,
            3,
            "sigmoid",
        ),
        # Standalone FFN-only (W4A8DecodeFfnKernel) + inline 1-bit CSF on N256 (I_local=768)
        (EPILOGUE_FUSED_NEXT_PRE_ATTN, True, False, 768, True, True, 32, 6, "sigmoid"),
    ],
)
def test_w4a8_epilogues_csf_n64_tail_and_draft_tp1(
    epilogue_mode: int,
    run_ffn_fn: bool,
    write_stream_mean: bool,
    inter_local: int,
    csf_inline: bool,
    ffn_only: bool,
    experts: int,
    top_k: int,
    score_func: str,
):
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    m = 4
    hidden_size = 5120
    local_groups = 2
    rank_dim = 1024
    group_width = 4096

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=csf_inline,
        device=device,
        has_image_bias=True,
        has_valid_tokens=True,
    )
    inp_for_run = (
        torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
        if ffn_only
        else d["attn_out"]
    )
    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=16,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=csf_inline,
        epilogue_mode=epilogue_mode,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        score_func=score_func,
        has_image_bias=True,
        has_valid_tokens=True,
        ffn_only=ffn_only,
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)

    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    n_pad = ((m + 127) // 128) * 128
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    next_y_sf_mma = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
    stream_mean = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    head_hidden = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    runner(
        attn_out=inp_for_run,
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        ffn_post_in=d["ffn_post_in"],
        ffn_comb_in=d["ffn_comb_in"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        image_bias=d["image_bias"],
        image_mask=d["image_mask"],
        num_valid_tokens=d["num_valid_tokens"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
        stream_mean=stream_mean,
        head_hidden=head_hidden,
    )
    torch.cuda.synchronize(device)

    ref = _full_layer_fp32_reference(
        attn_outs_all=[inp_for_run],
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_deq_all=[d["wo_a_deq"]],
        wo_b_deq_all=[d["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=d["resid_in"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        token_scale=None,
        ffn_fn=d["ffn_fn"] if run_ffn_fn else None,
        ffn_scale=d["ffn_scale"] if run_ffn_fn else None,
        ffn_bias=d["ffn_bias"] if run_ffn_fn else None,
        ffn_post_in=d["ffn_post_in"],
        ffn_comb_in=d["ffn_comb_in"],
        next_norm_w=d["next_norm_w"],
        router_w=d["router_w"],
        correction_bias=d["correction_bias"],
        image_bias=d["image_bias"],
        image_mask=d["image_mask"],
        num_valid_tokens=d["num_valid_tokens"],
        w13_deq_all=[d["w13_deq"]],
        alpha13=d["alpha13"],
        w2_deq_all=[d["w2_deq"]],
        alpha2=d["alpha2"],
        sh_gu_deq_all=None,
        sh_down_deq_all=None,
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func=score_func,
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=epilogue_mode,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        fuse_inv_rope=True,
        ffn_only=ffn_only,
        max_tokens=16,
    )
    valid_m = (
        int(d["num_valid_tokens"].item()) if d["num_valid_tokens"] is not None else m
    )
    _assert_close_cos(
        resid_out[:valid_m], ref["resid_out"][:valid_m], label="epilogue resid_out"
    )
    if epilogue_mode != EPILOGUE_POST_ONLY:
        _assert_close_cos(
            next_y_norm[:valid_m],
            ref["next_y_norm"][:valid_m],
            label="epilogue next_y_norm",
        )
    if write_stream_mean:
        _assert_close_cos(
            stream_mean[:valid_m],
            ref["stream_mean"][:valid_m],
            label="epilogue stream_mean",
        )
    if epilogue_mode == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED:
        _assert_close_cos(
            head_hidden[:valid_m],
            ref["head_hidden"][:valid_m],
            label="epilogue head_hidden",
        )


@pytest.mark.parametrize("inter_local,experts", [(2304, 32), (576, 384)])
def test_w4a8_midm_csf_m64_e384_parity_tp1(inter_local: int, experts: int):
    """Regression guard: MidM (M=64) inline 1-bit CSF parity for k_slices_fc2 > 8 (TP1) & E=384 n64_tail (TP4)."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    m = 64
    hidden_size = 5120
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    shared_inter = 576

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=True,
        device=device,
    )
    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=64,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=True,
        transport="bypass",
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)

    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    n_pad = ((m + 127) // 128) * 128
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    next_y_sf_mma = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    runner(
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        sh_gu_w=d["sh_gu_w"],
        sh_gu_s=d["sh_gu_s"],
        sh_down_w=d["sh_down_w"],
        sh_down_s=d["sh_down_s"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)

    ref = _full_layer_fp32_reference(
        attn_outs_all=[d["attn_out"]],
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_deq_all=[d["wo_a_deq"]],
        wo_b_deq_all=[d["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=d["resid_in"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        token_scale=None,
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        ffn_post_in=None,
        ffn_comb_in=None,
        next_norm_w=d["next_norm_w"],
        router_w=d["router_w"],
        correction_bias=d["correction_bias"],
        image_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_deq_all=[d["w13_deq"]],
        alpha13=d["alpha13"],
        w2_deq_all=[d["w2_deq"]],
        alpha2=d["alpha2"],
        sh_gu_deq_all=[d["sh_gu_deq"]],
        sh_down_deq_all=[d["sh_down_deq"]],
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn=True,
        write_stream_mean=False,
        fuse_inv_rope=True,
        ffn_only=False,
        max_tokens=64,
    )
    _assert_close_cos(
        resid_out, ref["resid_out"], label=f"MidM CSF I={inter_local} resid_out"
    )
    _assert_close_cos(
        next_y_norm, ref["next_y_norm"], label=f"MidM CSF I={inter_local} next_y_norm"
    )


def test_w4a8_decode_has_attn_fn_false_precomputed_mhc():
    """Verify has_attn_fn=False with caller-precomputed mHC matches has_attn_fn=True bit-for-bit."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    from b12x.decode._mhc_norm import mhc_fn_sinkhorn_reference

    m, hidden_size = 4, 5120
    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=576,
        experts=32,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=576,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    attn_pre_ref, attn_post_ref, attn_comb_ref = mhc_fn_sinkhorn_reference(
        d["resid_in"], d["attn_fn"], d["attn_scale"], d["attn_bias"]
    )
    common = dict(
        hidden_size=hidden_size,
        inter_local=576,
        experts=32,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=576,
        world_size=1,
        rank=0,
        max_tokens=16,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        fn_is_bf16=False,
        norm_is_bf16=True,
    )
    r_true = compile_w4a8_decode_layer(0, has_attn_fn=True, **common)
    r_false = compile_w4a8_decode_layer(0, has_attn_fn=False, **common)

    outs = {}
    for label, runner, extra in (
        ("true", r_true, {}),
        (
            "false",
            r_false,
            dict(
                attn_post_in=attn_post_ref.contiguous(),
                attn_comb_in=attn_comb_ref.contiguous(),
                attn_pre_in=attn_pre_ref.contiguous(),
            ),
        ),
    ):
        scratch = torch.empty(
            (runner.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        init_w4a8_decode_scratch(scratch, runner.layout)
        resid_out = torch.empty_like(d["resid_in"])
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
        next_y_sf_rows = torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_y_sf_mma = torch.empty((128 * 160,), dtype=torch.uint8, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
        runner(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
            **extra,
        )
        torch.cuda.synchronize(device)
        outs[label] = (resid_out, next_y_norm)

    _assert_close_cos(
        outs["false"][0], outs["true"][0], label="has_attn_fn=False resid_out"
    )
    _assert_close_cos(
        outs["false"][1], outs["true"][1], label="has_attn_fn=False next_y_norm"
    )


def test_w4a8_decode_preparation_session_integration():
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    plan = plan_decode_layer(
        backend="w4a8",
        world_size=1,
        rank=0,
        hidden_size=5120,
        inter_local=576,
        experts=32,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        max_tokens=8,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )
    prepared = prepare_default(
        plan.request(
            name="w4a8_decode_tp1",
            prepare_call=lambda _s: PreparedCall(run=lambda: None),
        )
    )
    state = prepared.state
    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=4,
        hidden_size=5120,
        inter_local=576,
        experts=32,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    scratch = torch.empty((state.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_w4a8_decode_scratch(scratch, state.layout)
    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((4, 5120), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((4, 5120), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty((4, 5120 // 32), dtype=torch.uint8, device=device)
    next_y_sf_mma = torch.empty((128 * 160,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((4, 4), dtype=torch.float32, device=device)
    run_w4a8_decode_layer(
        plan,
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(resid_out.float()).all()
    assert torch.isfinite(next_y_norm.float()).all()


# ---------------------------------------------------------------------------
# Multi-GPU TP3 (I_local=768, G=3 with Rank-2 pad-skip!) & TP4 (I_local=576, G=2)
# Parity + Cross-rank 0-ULP bit identity + 100-iter CUDA-graph replay!
# ---------------------------------------------------------------------------


def _w4a8_tp_worker(
    rank: int,
    world_size: int,
    port: int,
    inter_local: int,
    local_groups: int,
    batch_sizes: list[int],
    csf_inline: bool,
    err_queue,
):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=240),
        )
        pg = dist.group.WORLD
        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=pg, device=device, max_size=8 * 1024 * 1024
        )
        hidden_size = 5120
        experts = 32
        top_k = 6
        rank_dim = 1024
        group_width = 4096
        shared_inter = 256
        # TP3 Rank 2 has 2 real groups out of 3 (group 2 is poisoned zero-pad -> skipped at runtime!)
        active_wo_groups = 2 if (world_size == 3 and rank == 2) else local_groups

        for m in batch_sizes:
            max_tokens = 16 if m <= 16 else 64
            transport, eff_wire = resolve_tile_ar_transport(m, world_size)
            peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
                decode_channel_sentinel_params(channel, capturing=True)
            )
            num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
                max_tokens, hidden_size, shard_packs, two_shot=(transport == "rsag")
            )
            d = _build_synthetic_layer_inputs(
                rank=rank,
                world_size=world_size,
                m=m,
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                local_groups=local_groups,
                rank_dim=rank_dim,
                group_width=group_width,
                shared_inter=shared_inter,
                weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
                csf_inline=csf_inline,
                device=device,
                active_wo_groups=active_wo_groups,
            )
            runner = compile_w4a8_decode_layer(
                rank,
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                local_groups=local_groups,
                rank_dim=rank_dim,
                group_width=group_width,
                shared_inter=shared_inter,
                world_size=world_size,
                rank=rank,
                max_tokens=max_tokens,
                weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
                csf_inline=csf_inline,
                transport=transport,
                wire_mode=eff_wire,
                device_slot_selection=dev_slot,
                slot_bias=slot_bias,
                num_banks=num_banks,
            )
            scratch = torch.empty(
                (runner.layout.total_bytes,), dtype=torch.uint8, device=device
            )
            init_w4a8_decode_scratch(scratch, runner.layout)
            resid_out = torch.empty_like(d["resid_in"])
            next_y_norm = torch.empty(
                (m, hidden_size), dtype=torch.bfloat16, device=device
            )
            next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
            next_y_sf_rows = torch.empty(
                (m, hidden_size // 32), dtype=torch.uint8, device=device
            )
            n_pad = ((m + 127) // 128) * 128
            k_pad = (((hidden_size // 32) + 3) // 4) * 4
            next_y_sf_mma = torch.empty(
                (n_pad * k_pad,), dtype=torch.uint8, device=device
            )
            next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

            def _launch(stream=None):
                runner(
                    attn_out=d["attn_out"],
                    resid_in=d["resid_in"],
                    resid_out=resid_out,
                    w13_rp=d["w13_rp"],
                    w13_sfb=d["w13_sfb"],
                    alpha13=d["alpha13"],
                    w2_rp=d["w2_rp"],
                    w2_sfb=d["w2_sfb"],
                    alpha2=d["alpha2"],
                    router_w=d["router_w"],
                    scratch=scratch,
                    positions=d["positions"],
                    cos_sin=d["cos_sin"],
                    wo_a_w=d["wo_a_w"],
                    wo_a_s=d["wo_a_s"],
                    wo_b_w=d["wo_b_w"],
                    wo_b_s=d["wo_b_s"],
                    attn_fn=d["attn_fn"],
                    attn_scale=d["attn_scale"],
                    attn_bias=d["attn_bias"],
                    ffn_norm_w=d["ffn_norm_w"],
                    ffn_fn=d["ffn_fn"],
                    ffn_scale=d["ffn_scale"],
                    ffn_bias=d["ffn_bias"],
                    next_norm_w=d["next_norm_w"],
                    correction_bias=d["correction_bias"],
                    sh_gu_w=d["sh_gu_w"],
                    sh_gu_s=d["sh_gu_s"],
                    sh_down_w=d["sh_down_w"],
                    sh_down_s=d["sh_down_s"],
                    next_y_norm=next_y_norm,
                    next_y_fp8=next_y_fp8,
                    next_y_sf_rows=next_y_sf_rows,
                    next_y_sf_mma=next_y_sf_mma,
                    next_pre_mix=next_pre_mix,
                    peer_table_address=peer_tbl,
                    signal_table_address=sig_tbl,
                    shard_packs=shard_packs,
                    region_packs=region_packs,
                    bank_stride_packs=bank_stride,
                    ag_off_packs=ag_off,
                    active_wo_groups=active_wo_groups,
                    stream=stream,
                )

            _launch()
            torch.cuda.synchronize(device)
            dist.barrier()

            # Cross-rank 0-ULP bit-identity across ALL ranks!
            all_res = [torch.empty_like(resid_out) for _ in range(world_size)]
            all_yn = [torch.empty_like(next_y_norm) for _ in range(world_size)]
            dist.all_gather(all_res, resid_out)
            dist.all_gather(all_yn, next_y_norm)
            for r in range(1, world_size):
                assert torch.equal(
                    all_res[r].view(torch.uint16), all_res[0].view(torch.uint16)
                ), f"TP{world_size} M={m} resid_out cross-rank bit mismatch on rank {r}"
                assert torch.equal(
                    all_yn[r].view(torch.uint16), all_yn[0].view(torch.uint16)
                ), (
                    f"TP{world_size} M={m} next_y_norm cross-rank bit mismatch on rank {r}"
                )

            # Numerical parity vs exact multi-rank FP32 reference on rank 0.
            attn_all = [torch.empty_like(d["attn_out"]) for _ in range(world_size)]
            wo_a_all = [torch.empty_like(d["wo_a_deq"]) for _ in range(world_size)]
            wo_b_all = [torch.empty_like(d["wo_b_deq"]) for _ in range(world_size)]
            w13_all = [torch.empty_like(d["w13_deq"]) for _ in range(world_size)]
            w2_all = [torch.empty_like(d["w2_deq"]) for _ in range(world_size)]
            sh_gu_all = [torch.empty_like(d["sh_gu_deq"]) for _ in range(world_size)]
            sh_dn_all = [torch.empty_like(d["sh_down_deq"]) for _ in range(world_size)]
            dist.all_gather(attn_all, d["attn_out"])
            dist.all_gather(wo_a_all, d["wo_a_deq"])
            dist.all_gather(wo_b_all, d["wo_b_deq"])
            dist.all_gather(w13_all, d["w13_deq"])
            dist.all_gather(w2_all, d["w2_deq"])
            dist.all_gather(sh_gu_all, d["sh_gu_deq"])
            dist.all_gather(sh_dn_all, d["sh_down_deq"])
            if rank == 0:
                ag_list = [
                    (2 if (world_size == 3 and r == 2) else local_groups)
                    for r in range(world_size)
                ]
                ref = _full_layer_fp32_reference(
                    attn_outs_all=attn_all,
                    positions=d["positions"],
                    cos_sin=d["cos_sin"],
                    wo_a_deq_all=wo_a_all,
                    wo_b_deq_all=wo_b_all,
                    active_wo_groups_all=ag_list,
                    resid_in=d["resid_in"],
                    attn_fn=d["attn_fn"],
                    attn_scale=d["attn_scale"],
                    attn_bias=d["attn_bias"],
                    ffn_norm_w=d["ffn_norm_w"],
                    token_scale=None,
                    ffn_fn=d["ffn_fn"],
                    ffn_scale=d["ffn_scale"],
                    ffn_bias=d["ffn_bias"],
                    ffn_post_in=None,
                    ffn_comb_in=None,
                    next_norm_w=d["next_norm_w"],
                    router_w=d["router_w"],
                    correction_bias=d["correction_bias"],
                    image_bias=None,
                    image_mask=None,
                    num_valid_tokens=None,
                    w13_deq_all=w13_all,
                    alpha13=d["alpha13"],
                    w2_deq_all=w2_all,
                    alpha2=d["alpha2"],
                    sh_gu_deq_all=sh_gu_all,
                    sh_down_deq_all=sh_dn_all,
                    hidden_size=hidden_size,
                    local_groups=local_groups,
                    rank_dim=rank_dim,
                    group_width=group_width,
                    top_k=top_k,
                    score_func="sigmoid",
                    renormalize=True,
                    routed_scaling_factor=1.0,
                    epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                    run_ffn_fn=True,
                    write_stream_mean=False,
                    fuse_inv_rope=True,
                    ffn_only=False,
                    max_tokens=max_tokens,
                )
                _assert_close_cos(
                    resid_out,
                    ref["resid_out"],
                    label=f"TP{world_size} M={m} csf={csf_inline} resid_out",
                )
                _assert_close_cos(
                    next_y_norm,
                    ref["next_y_norm"],
                    label=f"TP{world_size} M={m} csf={csf_inline} next_y_norm",
                )

            # 100-iteration CUDA-graph replay stability check on M=1 and M=16!
            if m in (1, 16):
                stream = torch.cuda.Stream(device=device)
                expected_res_bits = resid_out.view(torch.uint16).clone()
                expected_yn_bits = next_y_norm.view(torch.uint16).clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    with torch.cuda.graph(graph, stream=stream):
                        _launch(stream=stream)
                stream.synchronize()
                dist.barrier()
                for it in range(100):
                    with torch.cuda.stream(stream):
                        graph.replay()
                stream.synchronize()
                dist.barrier()
                assert torch.equal(resid_out.view(torch.uint16), expected_res_bits), (
                    f"TP{world_size} M={m} CUDA-graph 100-iter replay drift in resid_out"
                )
                assert torch.equal(next_y_norm.view(torch.uint16), expected_yn_bits), (
                    f"TP{world_size} M={m} CUDA-graph 100-iter replay drift in next_y_norm"
                )

        channel.close()
        dist.destroy_process_group()
    except BaseException:  # pragma: no cover
        import traceback

        err_queue.put((rank, traceback.format_exc()))
        raise


@pytest.mark.parametrize(
    "world_size,inter_local,local_groups,csf_inline",
    [
        (4, 576, 2, False),  # TP4 n64_tail dense
        (4, 576, 2, True),  # TP4 n64_tail inline 1-bit CSF
        (3, 768, 3, False),  # TP3 N256 + Rank-2 active_wo_groups=2 zero-pad skip!
        (3, 768, 3, True),  # TP3 N256 + inline 1-bit CSF + Rank-2 pad skip!
    ],
)
def test_w4a8_decode_multi_gpu_tp3_tp4_parity_and_graph(
    world_size: int, inter_local: int, local_groups: int, csf_inline: bool
):
    _require_sm120(world_size)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    mp.spawn(
        _w4a8_tp_worker,
        args=(
            world_size,
            port,
            inter_local,
            local_groups,
            [1, 4, 8, 16, 32],
            csf_inline,
            q,
        ),
        nprocs=world_size,
        join=True,
    )
    if not q.empty():
        rank, tb = q.get()
        pytest.fail(f"TP{world_size} worker rank {rank} failed:\n{tb}")


def test_decode_offline_compile_pool_workers():
    """Verify compile_w4a8_decode_layer and TrellisMX pre/post factories run inside offline CompilePool workers."""
    _require_sm120(1)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    requests = []
    backends = ("w4a8", "w4a8_ffn", "trellismx_p8")
    for backend in backends:
        query = DecodeLayerQuery(
            backend=backend,
            hidden_size=5120,
            inter_local=256,
            experts=16,
            top_k=6,
            local_groups=2,
            rank_dim=1024,
            group_width=512,
            shared_inter=256,
            world_size=1,
            rank=0,
            max_tokens=16,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
            csf_inline=False,
        )
        plan = plan_decode_layer(query)
        requests.append(
            plan.request(
                name=f"offline_worker_{backend}",
                prepare_call=lambda _s: PreparedCall(run=lambda: None),
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2, reclaim_programs=False
    ) as session:
        result = session.prepare(requests)
        for backend in backends:
            plan = result.plans[f"offline_worker_{backend}"]
            state = (
                plan.prepared.state
                if plan.prepared is not None
                else plan._materialize(plan.selection, device)
            )
            assert state.runner.measured_blocks_per_sm is not None
            assert state.runner.measured_blocks_per_sm >= 2, (
                f"{backend} runner measured_blocks_per_sm={state.runner.measured_blocks_per_sm}"
            )
            if state.post_runner is not None:
                assert state.post_runner.measured_blocks_per_sm is not None
                assert state.post_runner.measured_blocks_per_sm >= 2, (
                    f"{backend} post_runner measured_blocks_per_sm={state.post_runner.measured_blocks_per_sm}"
                )


@pytest.mark.parametrize(
    "m,valid_seq",
    [
        (8, (1, 6, 4, 0, 8)),
        (16, (1, 8, 16)),
        (32, (1, 8, 32)),
    ],
)
def test_w4a8_dynamic_valid_rows_cudagraph_replay_tp1(
    m: int, valid_seq: tuple[int, ...]
):
    """Verify dynamic eff_rows clamping across CUDA-graph replays with poisoned work_scratch."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    hidden_size, inter_local, experts, top_k = 5120, 256, 32, 6
    local_groups, rank_dim, group_width, shared_inter = 2, 1024, 512, 256

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
        has_image_bias=True,
        has_valid_tokens=True,
    )
    runner = compile_w4a8_decode_layer(
        0,
        max_tokens=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        shared_inter=shared_inter,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        rank=0,
        world_size=1,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        has_attn_fn=True,
        run_ffn_fn=True,
        fuse_inv_rope=True,
        score_func="sqrtsoftplus",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=True,
        has_valid_tokens=True,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        emit_next_mxfp8=True,
    )
    scratch = torch.empty((runner.layout.sync_bytes,), dtype=torch.uint8, device=device)
    work_scratch = torch.full(
        (runner.layout.work_bytes,), 0xA5, dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    num_valid_buf = torch.tensor([m], dtype=torch.int32, device=device)
    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.float8_e4m3fn, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_y_sf_mma = torch.zeros(
        (((m + 127) // 128) * 128, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    stream = torch.cuda.Stream(device=device)

    def _call():
        runner(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            work_scratch=work_scratch,
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            image_bias=d["image_bias"],
            image_mask=d["image_mask"],
            num_valid_tokens=num_valid_buf,
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
            stream=stream,
        )

    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        _call()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        _call()
    stream.synchronize()

    for v in valid_seq:
        with torch.cuda.stream(stream):
            work_scratch.fill_(0x5A)
            num_valid_buf.fill_(v)
            g.replay()
        stream.synchronize()
        if v > 0:
            ref = _full_layer_fp32_reference(
                attn_outs_all=[d["attn_out"]],
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_deq_all=[d["wo_a_deq"]],
                wo_b_deq_all=[d["wo_b_deq"]],
                active_wo_groups_all=[local_groups],
                resid_in=d["resid_in"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                token_scale=None,
                ffn_fn=d["ffn_fn"],
                ffn_scale=d["ffn_scale"],
                ffn_bias=d["ffn_bias"],
                ffn_post_in=d["ffn_post_in"],
                ffn_comb_in=d["ffn_comb_in"],
                next_norm_w=d["next_norm_w"],
                router_w=d["router_w"],
                correction_bias=d["correction_bias"],
                image_bias=d["image_bias"],
                image_mask=d["image_mask"],
                num_valid_tokens=torch.tensor([v], dtype=torch.int32, device=device),
                w13_deq_all=[d["w13_deq"]],
                alpha13=d["alpha13"],
                w2_deq_all=[d["w2_deq"]],
                alpha2=d["alpha2"],
                sh_gu_deq_all=[d["sh_gu_deq"]],
                sh_down_deq_all=[d["sh_down_deq"]],
                hidden_size=hidden_size,
                local_groups=local_groups,
                rank_dim=rank_dim,
                group_width=group_width,
                top_k=top_k,
                score_func="sqrtsoftplus",
                renormalize=True,
                routed_scaling_factor=1.0,
                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                run_ffn_fn=True,
                write_stream_mean=False,
                fuse_inv_rope=True,
                ffn_only=False,
                max_tokens=m,
            )
            _assert_close_cos(
                resid_out[:v], ref["resid_out"][:v], label=f"dyn m={m} v={v} resid_out"
            )
            _assert_close_cos(
                next_y_norm[:v],
                ref["next_y_norm"][:v],
                label=f"dyn m={m} v={v} next_y_norm",
            )
            _assert_close_cos(
                next_pre_mix[:v],
                ref["next_pre_mix"][:v],
                label=f"dyn m={m} v={v} next_pre_mix",
            )
            assert not torch.isnan(resid_out[:v]).any()
            assert not torch.isnan(next_y_norm[:v]).any()


def _eager_and_slot_bias1_worker(rank: int, world_size: int, port: int, err_queue):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=180),
        )
        pg = dist.group.WORLD
        # Sufficient for 3-bank Lamport separation at m=4, H=5120.
        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=pg, device=device, max_size=8 * 1024 * 1024
        )
        m, hidden_size, inter_local, experts, top_k = 4, 5120, 256, 32, 6
        local_groups, rank_dim, group_width, shared_inter = 2, 1024, 512, 256
        d = _build_synthetic_layer_inputs(
            rank=rank,
            world_size=world_size,
            m=m,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=shared_inter,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
            csf_inline=False,
            device=device,
        )
        plan = plan_decode_layer(
            DecodeLayerQuery(
                backend="w4a8",
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                local_groups=local_groups,
                rank_dim=rank_dim,
                group_width=group_width,
                shared_inter=shared_inter,
                world_size=world_size,
                rank=rank,
                max_tokens=16,
                weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                emit_next_mxfp8=True,
                has_attn_fn=True,
                run_ffn_fn=True,
            )
        )
        prepared = prepare_default(
            plan.request(
                name="w4a8_decode_eager_tp2",
                prepare_call=lambda _s: PreparedCall(run=lambda: None),
            )
        )
        layout = prepared.state.layout
        scratch = torch.empty((layout.total_bytes,), dtype=torch.uint8, device=device)
        init_w4a8_decode_scratch(scratch, layout)

        resid_out = torch.empty_like(d["resid_in"])
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty(
            (m, hidden_size), dtype=torch.float8_e4m3fn, device=device
        )
        next_y_sf_rows = torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_y_sf_mma = torch.zeros(
            (128, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

        call_kw = dict(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
        )

        # 1. Three consecutive eager multi-GPU launches (crosses odd eager_slot & epoch&1==1).
        for step in range(3):
            resid_out.zero_()
            next_y_norm.zero_()
            run_w4a8_decode_layer(plan, scratch=scratch, channel=channel, **call_kw)
            torch.cuda.synchronize(device)
            if step == 0:
                ref_resid = resid_out.clone()
                ref_ynorm = next_y_norm.clone()
            else:
                assert torch.equal(resid_out, ref_resid), f"eager step {step} drift"
                assert torch.equal(next_y_norm, ref_ynorm), f"eager step {step} ynorm"

        # 2. Verify bank-count mismatch (3-bank compiled plan vs 1-bank live channel) and
        #    eager dual-phase single-bank rejection (1-bank compiled plan, use_pdl=False).
        from dataclasses import replace as _replace_state
        from types import SimpleNamespace as _SimpleNamespace
        from b12x.decode import (
            DecodeLayerConfig as _DecodeLayerConfig,
            _ops as decode_ops,
        )

        state_obj = plan._prepared.state
        orig_peek = decode_ops._peek_sentinel_params
        try:
            # 1-bank shard_packs fits 16 * (5120 // 8) = 10240 packs (< 3 * 10240 -> bank_stride=0).
            decode_ops._peek_sentinel_params = lambda _ch, **_kw: (
                1,
                1,
                10240,
                10240,
                False,
                0,
            )
            try:
                decode_ops._resolve_channel_ipc_kwargs(state_obj, channel, dual_ar=True)
            except ValueError as exc:
                assert "num_banks" in str(exc) and "does not match" in str(exc)
            else:
                raise AssertionError(
                    "expected ValueError on compiled-vs-channel bank-count mismatch"
                )

            # Separate 1-bank compiled plan exercises the eager dual-phase multi-bank guard.
            one_bank_state = _replace_state(
                state_obj,
                config=_DecodeLayerConfig(
                    transport=state_obj.config.transport, use_pdl=False
                ),
                runner=_SimpleNamespace(kernel=_SimpleNamespace(num_banks=1)),
            )
            try:
                decode_ops._resolve_channel_ipc_kwargs(
                    one_bank_state, channel, dual_ar=True
                )
            except ValueError as exc:
                assert "multi-bank" in str(exc)
            else:
                raise AssertionError(
                    "expected ValueError on 1-bank eager dual-AR channel"
                )
        finally:
            decode_ops._peek_sentinel_params = orig_peek

        # 3. Ensure odd eager_slot -> graph capture latches slot_bias=1, then interleave with
        #    PCIeOneshotAllReduce in ONE CUDA graph and replay 10x.
        from dataclasses import replace as _replace
        from b12x.comm.pcie import _oneshot_preparation as one_prep
        from b12x.preparation import FrozenMapping

        os_in = torch.full(
            (m, hidden_size), float(rank + 1), dtype=torch.bfloat16, device=device
        )
        os_out = torch.empty_like(os_in)
        q_os = one_prep.query_from_runtime(
            channel,
            surface="OneshotAllReduce.all_reduce",
            call={"inp": os_in, "out": os_out},
        )
        q_os = _replace(
            q_os,
            call=FrozenMapping({**q_os.call, "threads": 128, "blocks": 8}),
        )
        os_plan = one_prep.plan(q_os, runtime=channel)

        def _prepare_os_call(state, source=os_in, out=os_out):
            return one_prep._prepare_plain_call(state, inp=source, out=out)

        prepare_default(
            os_plan.request(
                name="w4a8_interleave_os",
                prepare_call=_prepare_os_call,
            )
        )
        _, _, _, _, dev_slot_pre, _ = decode_channel_sentinel_params(
            channel, capturing=False
        )
        assert not dev_slot_pre
        for _ in range(2):
            _, _, _, _, _, sb = decode_channel_sentinel_params(channel, capturing=True)
            if sb == 1:
                break
            channel.all_reduce(os_in, out=os_out, plan=os_plan)
            torch.cuda.synchronize(device)

        dist.barrier()
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            with torch.cuda.graph(g, stream=stream):
                run_w4a8_decode_layer(
                    plan, scratch=scratch, channel=channel, stream=stream, **call_kw
                )
                channel.all_reduce(os_in, out=os_out, plan=os_plan)
        stream.synchronize()
        expected_os = torch.full_like(os_out, float(sum(range(1, world_size + 1))))
        for _ in range(10):
            resid_out.zero_()
            os_out.zero_()
            g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(resid_out, ref_resid)
        assert torch.equal(os_out, expected_os)
        g.reset()
        channel.close()
        dist.destroy_process_group()
    except BaseException:
        import traceback

        err_queue.put((rank, traceback.format_exc()))


def test_decode_ops_eager_and_slot_bias1_multi_gpu():
    """Regression: _ops.py forwards runtime slot_mode for eager multi-GPU & slot_bias=1 graphs."""
    _require_sm120(2)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    mp.spawn(_eager_and_slot_bias1_worker, args=(2, port, q), nprocs=2, join=True)
    if not q.empty():
        rank, tb = q.get()
        pytest.fail(f"eager/slot_bias=1 TP2 rank {rank} failed:\n{tb}")


@pytest.mark.parametrize("m", [4, 32])
def test_w4a8_decode_full_layer_multi_replay_cuda_graph(m: int):
    """Regression: full-layer (ffn_only=False) W4A8 entry-arrival epoch barrier stays deadlock-free
    and bit-identical across repeated CUDA-graph replays in SmallM and MidM regimes."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    hidden_size, inter_local, experts, top_k = 5120, 576, 64, 6
    local_groups, rank_dim, group_width = 2, 1024, 4096
    max_tokens = 16 if m <= 16 else 64
    data = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    runner = compile_w4a8_decode_layer(
        0,
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    resid_out = torch.empty_like(data["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.float8_e4m3fn, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_y_sf_mma = torch.zeros(
        (((m + 127) // 128) * 128, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
    call_kw = dict(
        attn_out=data["attn_out"],
        resid_in=data["resid_in"],
        resid_out=resid_out,
        w13_rp=data["w13_rp"],
        w13_sfb=data["w13_sfb"],
        alpha13=data["alpha13"],
        w2_rp=data["w2_rp"],
        w2_sfb=data["w2_sfb"],
        alpha2=data["alpha2"],
        router_w=data["router_w"],
        scratch=scratch,
        positions=data["positions"],
        cos_sin=data["cos_sin"],
        wo_a_w=data["wo_a_w"],
        wo_a_s=data["wo_a_s"],
        wo_b_w=data["wo_b_w"],
        wo_b_s=data["wo_b_s"],
        attn_fn=data["attn_fn"],
        attn_scale=data["attn_scale"],
        attn_bias=data["attn_bias"],
        ffn_norm_w=data["ffn_norm_w"],
        ffn_fn=data["ffn_fn"],
        ffn_scale=data["ffn_scale"],
        ffn_bias=data["ffn_bias"],
        next_norm_w=data["next_norm_w"],
        correction_bias=data["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    runner(**call_kw)
    torch.cuda.synchronize(device)
    ref_resid = resid_out.clone()
    ref_ynorm = next_y_norm.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(**call_kw)
    for _ in range(32):
        resid_out.zero_()
        next_y_norm.zero_()
        g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(resid_out, ref_resid)
    assert torch.equal(next_y_norm, ref_ynorm)
    g.reset()


def test_w4a8_decode_smallm_inline_sh_no_epc2_fn1_regression():
    """Regression: rows=1 with experts<256 (use_fast_router_epc2=False), shared_inter>0,
    and run_ffn_fn=True must not let leftover Phase-2 CTAs poison fn1_arrive_off."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    m = 1
    hidden_size, inter_local, experts, top_k = 5120, 576, 248, 6
    local_groups, rank_dim, group_width, shared_inter = 2, 1024, 4096, 576
    data = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    runner = compile_w4a8_decode_layer(
        0,
        max_tokens=16,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    resid_out = torch.empty_like(data["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.float8_e4m3fn, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_y_sf_mma = torch.zeros(
        (128, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
    call_kw = dict(
        attn_out=data["attn_out"],
        resid_in=data["resid_in"],
        resid_out=resid_out,
        w13_rp=data["w13_rp"],
        w13_sfb=data["w13_sfb"],
        alpha13=data["alpha13"],
        w2_rp=data["w2_rp"],
        w2_sfb=data["w2_sfb"],
        alpha2=data["alpha2"],
        router_w=data["router_w"],
        scratch=scratch,
        positions=data["positions"],
        cos_sin=data["cos_sin"],
        wo_a_w=data["wo_a_w"],
        wo_a_s=data["wo_a_s"],
        wo_b_w=data["wo_b_w"],
        wo_b_s=data["wo_b_s"],
        attn_fn=data["attn_fn"],
        attn_scale=data["attn_scale"],
        attn_bias=data["attn_bias"],
        ffn_norm_w=data["ffn_norm_w"],
        ffn_fn=data["ffn_fn"],
        ffn_scale=data["ffn_scale"],
        ffn_bias=data["ffn_bias"],
        next_norm_w=data["next_norm_w"],
        correction_bias=data["correction_bias"],
        sh_gu_w=data["sh_gu_w"],
        sh_gu_s=data["sh_gu_s"],
        sh_down_w=data["sh_down_w"],
        sh_down_s=data["sh_down_s"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    ref = _full_layer_fp32_reference(
        attn_outs_all=[data["attn_out"]],
        positions=data["positions"],
        cos_sin=data["cos_sin"],
        wo_a_deq_all=[data["wo_a_deq"]],
        wo_b_deq_all=[data["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=data["resid_in"],
        attn_fn=data["attn_fn"],
        attn_scale=data["attn_scale"],
        attn_bias=data["attn_bias"],
        ffn_norm_w=data["ffn_norm_w"],
        token_scale=None,
        ffn_fn=data["ffn_fn"],
        ffn_scale=data["ffn_scale"],
        ffn_bias=data["ffn_bias"],
        ffn_post_in=None,
        ffn_comb_in=None,
        next_norm_w=data["next_norm_w"],
        router_w=data["router_w"],
        correction_bias=data["correction_bias"],
        image_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_deq_all=[data["w13_deq"]],
        alpha13=data["alpha13"],
        w2_deq_all=[data["w2_deq"]],
        alpha2=data["alpha2"],
        sh_gu_deq_all=[data["sh_gu_deq"]],
        sh_down_deq_all=[data["sh_down_deq"]],
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn=True,
        write_stream_mean=False,
        fuse_inv_rope=True,
        ffn_only=False,
        max_tokens=16,
    )
    runner(**call_kw)
    torch.cuda.synchronize(device)
    _assert_close_cos(
        resid_out, ref["resid_out"], label="inline_sh_no_epc2 resid_out", min_cos=0.999
    )
    _assert_close_cos(
        next_y_norm,
        ref["next_y_norm"],
        label="inline_sh_no_epc2 next_y_norm",
        min_cos=0.999,
    )
    # Verify fn1_arrive_off stays 0 and 16 CUDA-graph replays remain deadlock-free & bit-exact.
    fn1_arr = int(
        scratch.narrow(0, runner.layout.fn1_arrive_off, 4).view(torch.int32).item()
    )
    assert fn1_arr == 0, f"fn1_arrive_off poisoned after launch: {fn1_arr}"
    ref_resid = resid_out.clone()
    ref_ynorm = next_y_norm.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(**call_kw)
    for _ in range(16):
        resid_out.zero_()
        next_y_norm.zero_()
        g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(resid_out, ref_resid)
    assert torch.equal(next_y_norm, ref_ynorm)
    fn1_arr_after = int(
        scratch.narrow(0, runner.layout.fn1_arrive_off, 4).view(torch.int32).item()
    )
    assert fn1_arr_after == 0, f"fn1_arrive_off drifted after replays: {fn1_arr_after}"
    g.reset()


@pytest.mark.parametrize(
    "m,max_tokens,group_width,fuse_inv_rope,tail_only",
    [
        # MidM WO-A fallback (group_width=640 -> 640 % 256 != 0 -> wo_a_midm_smem_cta)
        # with signal strictly in the final K128 tile [512..639].
        (32, 32, 640, False, True),
        # Small live batch (m=8) executed on a MidM plan (max_tokens=32): exercises
        # capacity-aligned MXFP8 WO-A reference vs live-row heuristic.
        (8, 32, 4096, True, False),
    ],
)
def test_w4a8_decode_midm_tail_k128_and_small_live_batch_regression(
    m: int,
    max_tokens: int,
    group_width: int,
    fuse_inv_rope: bool,
    tail_only: bool,
) -> None:
    """Verify MidM WO-A tail K128 coverage (wo_a_midm_smem_cta) and small live batch on MidM plan."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    hidden_size, inter_local, experts, top_k = 5120, 576, 384, 6
    local_groups, rank_dim, shared_inter = 2, 1024, 0
    data = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    if tail_only:
        # Put ALL nonzero WO-A input signal strictly in columns [512..639] of each group
        # so any dropped trailing tile produces an all-zero WO-A contribution.
        ao_view = data["attn_out"].view(m, local_groups, group_width)
        ao_view[:, :, :512].zero_()
        ao_view[:, :, 512:].mul_(3.0)
        data["resid_in"].zero_()

    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        transport="bypass",
        wire_mode="bf16",
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        has_attn_fn=True,
        run_ffn_fn=True,
        write_stream_mean=False,
        has_token_scale=False,
        fuse_inv_rope=fuse_inv_rope,
    )
    if tail_only:
        assert not runner.kernel.is_small_m
        assert not runner.kernel.use_midm_mxfp8_wo_a
    else:
        assert not runner.kernel.is_small_m
        assert runner.kernel.use_midm_mxfp8_wo_a

    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    resid_out = torch.empty_like(data["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_y_sf_mma = torch.empty((128 * 160,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    runner(
        attn_out=data["attn_out"],
        resid_in=data["resid_in"],
        wo_a_w=data["wo_a_w"],
        wo_a_s=data["wo_a_s"],
        wo_b_w=data["wo_b_w"],
        wo_b_s=data["wo_b_s"],
        attn_fn=data["attn_fn"],
        attn_scale=data["attn_scale"],
        attn_bias=data["attn_bias"],
        ffn_norm_w=data["ffn_norm_w"],
        router_w=data["router_w"],
        w13_rp=data["w13_rp"],
        w13_sfb=data["w13_sfb"],
        alpha13=data["alpha13"],
        w2_rp=data["w2_rp"],
        w2_sfb=data["w2_sfb"],
        alpha2=data["alpha2"],
        resid_out=resid_out,
        scratch=scratch,
        positions=data["positions"],
        cos_sin=data["cos_sin"],
        ffn_fn=data["ffn_fn"],
        ffn_scale=data["ffn_scale"],
        ffn_bias=data["ffn_bias"],
        next_norm_w=data["next_norm_w"],
        correction_bias=data["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)
    ref = _full_layer_fp32_reference(
        attn_outs_all=[data["attn_out"]],
        positions=data["positions"],
        cos_sin=data["cos_sin"],
        wo_a_deq_all=[data["wo_a_deq"]],
        wo_b_deq_all=[data["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=data["resid_in"],
        attn_fn=data["attn_fn"],
        attn_scale=data["attn_scale"],
        attn_bias=data["attn_bias"],
        ffn_norm_w=data["ffn_norm_w"],
        token_scale=None,
        ffn_fn=data["ffn_fn"],
        ffn_scale=data["ffn_scale"],
        ffn_bias=data["ffn_bias"],
        ffn_post_in=None,
        ffn_comb_in=None,
        next_norm_w=data["next_norm_w"],
        router_w=data["router_w"],
        correction_bias=data["correction_bias"],
        image_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_deq_all=[data["w13_deq"]],
        alpha13=data["alpha13"],
        w2_deq_all=[data["w2_deq"]],
        alpha2=data["alpha2"],
        sh_gu_deq_all=None,
        sh_down_deq_all=None,
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn=True,
        write_stream_mean=False,
        fuse_inv_rope=fuse_inv_rope,
        ffn_only=False,
        max_tokens=max_tokens,
    )
    if tail_only:
        assert ref["resid_out"].float().abs().max().item() > 1e-2
        assert resid_out.float().abs().max().item() > 1e-2
    _assert_close_cos(
        resid_out,
        ref["resid_out"],
        label=f"midm_reg resid_out M={m} gw={group_width}",
        min_cos=0.998,
    )
    _assert_close_cos(
        next_y_norm,
        ref["next_y_norm"],
        label=f"midm_reg next_y_norm M={m} gw={group_width}",
        min_cos=0.998,
    )


def test_w4a8_decode_wide_hidden_8704_tail_rmsnorm():
    """Verify RMSNorm accumulates tile_sq beyond 32 tiles (H=8704 -> 34 tiles, tail-only signal)."""
    _require_sm120()
    device = torch.device("cuda:0")
    hidden_size = 8704  # 34 x 256-col tiles (> 32 warp lanes!)
    m, max_tokens = 4, 8
    inter_local, experts, top_k = 128, 32, 4
    local_groups, rank_dim, group_width = 1, 128, 512

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    # Place ALL nonzero signal strictly in the last 512 channels [8192..8703] (tiles 32 & 33).
    d["resid_in"][:, :, :8192].zero_()
    d["resid_in"][:, :, 8192:].mul_(4.0)
    d["attn_out"].zero_()
    d["w2_rp"].zero_()
    d["w2_deq"].zero_()

    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    next_y_sf_mma = torch.empty((128 * k_pad,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    runner(
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)
    ref = _full_layer_fp32_reference(
        attn_outs_all=[d["attn_out"]],
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_deq_all=[d["wo_a_deq"]],
        wo_b_deq_all=[d["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=d["resid_in"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        token_scale=None,
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        ffn_post_in=None,
        ffn_comb_in=None,
        next_norm_w=d["next_norm_w"],
        router_w=d["router_w"],
        correction_bias=d["correction_bias"],
        image_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_deq_all=[d["w13_deq"]],
        alpha13=d["alpha13"],
        w2_deq_all=[d["w2_deq"]],
        alpha2=d["alpha2"],
        sh_gu_deq_all=None,
        sh_down_deq_all=None,
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn=True,
        write_stream_mean=False,
        fuse_inv_rope=True,
        ffn_only=False,
        max_tokens=max_tokens,
    )
    assert next_y_norm[:, 8192:].float().norm().item() > 1.0
    _assert_close_cos(
        resid_out,
        ref["resid_out"],
        label="H=8704 tail-only resid_out",
        min_cos=0.9999,
        max_rel_l2=0.01,
    )
    _assert_close_cos(
        next_y_norm,
        ref["next_y_norm"],
        label="H=8704 tail-only next_y_norm",
        min_cos=0.9999,
        max_rel_l2=0.01,
    )


@pytest.mark.parametrize("m,max_tokens", [(4, 8), (20, 32)])
def test_w4a8_decode_non_pow2_rope_head_dim_192(m: int, max_tokens: int):
    """Verify non-power-of-two head_dim=192 (nope=128, rope=64) inverse-RoPE across SmallM & MidM."""
    _require_sm120()
    device = torch.device("cuda:0")
    hidden_size, inter_local = 1024, 128
    experts, top_k = 32, 4
    local_groups, rank_dim, group_width = 1, 128, 768
    head_dim, nope_dim, rope_dim = 192, 128, 64

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    # Strong asymmetric cos/sin and large RoPE channels so wrong modulo/bitmask fails loudly.
    d["cos_sin"][:, :32] = 0.0
    d["cos_sin"][:, 32:] = 1.0
    d["resid_in"].zero_()

    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        fuse_inv_rope=True,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    next_y_sf_mma = torch.empty((128 * k_pad,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    runner(
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)
    work = scratch[runner.layout.sync_bytes :]
    got_y_ffn = (
        work.narrow(0, runner.layout.y_ffn_norm_off, m * hidden_size * 2)
        .view(torch.bfloat16)
        .view(m, hidden_size)
    )
    ao_rot_ref = _inv_rope_ref(
        d["attn_out"],
        d["positions"],
        d["cos_sin"],
        local_groups=local_groups,
        group_width=group_width,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    wo_b_ref = (ao_rot_ref[:, 0, :] @ d["wo_a_deq"][0].T) @ d["wo_b_deq"].T
    ap, apo, ac = mhc_fn_sinkhorn_reference(
        d["resid_in"], d["attn_fn"], d["attn_scale"], d["attn_bias"]
    )
    attn_ref = mhc_post_contract_norm_reference(
        wo_b_ref.to(torch.bfloat16),
        d["resid_in"],
        apo,
        ac,
        ap,
        d["ffn_norm_w"],
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    _assert_close_cos(
        got_y_ffn,
        attn_ref["y_norm"],
        label=f"non-pow2 head_dim=192 M={m} y_ffn_norm",
        min_cos=0.998,
    )
    ref = _full_layer_fp32_reference(
        attn_outs_all=[d["attn_out"]],
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_deq_all=[d["wo_a_deq"]],
        wo_b_deq_all=[d["wo_b_deq"]],
        active_wo_groups_all=[local_groups],
        resid_in=d["resid_in"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        token_scale=None,
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        ffn_post_in=None,
        ffn_comb_in=None,
        next_norm_w=d["next_norm_w"],
        router_w=d["router_w"],
        correction_bias=d["correction_bias"],
        image_bias=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_deq_all=[d["w13_deq"]],
        alpha13=d["alpha13"],
        w2_deq_all=[d["w2_deq"]],
        alpha2=d["alpha2"],
        sh_gu_deq_all=None,
        sh_down_deq_all=None,
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=1.0,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn=True,
        write_stream_mean=False,
        fuse_inv_rope=True,
        ffn_only=False,
        max_tokens=max_tokens,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    _assert_close_cos(
        resid_out,
        ref["resid_out"],
        label=f"non-pow2 head_dim=192 M={m} resid_out",
        min_cos=0.998,
    )
    _assert_close_cos(
        next_y_norm,
        ref["next_y_norm"],
        label=f"non-pow2 head_dim=192 M={m} next_y_norm",
        min_cos=0.998,
    )


def test_w4a8_decode_unnormalized_softmax_and_required_tensors():
    """Verify unnormalized softmax returns raw logits (0 for all-zero logits) and required tensors fail closed."""
    _require_sm120()
    device = torch.device("cuda:0")
    hidden_size, inter_local, experts, top_k = 1024, 128, 32, 4
    m, max_tokens = 4, 8
    local_groups, rank_dim, group_width = 1, 128, 512

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
    )
    runner = compile_w4a8_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        score_func="softmax",
        renormalize=False,
        has_correction_bias=True,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    scratch = torch.empty(
        (runner.layout.total_bytes,), dtype=torch.uint8, device=device
    )
    init_w4a8_decode_scratch(scratch, runner.layout)
    resid_out = torch.empty_like(d["resid_in"])
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    next_y_sf_mma = torch.empty((128 * k_pad,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    # 1) Omitting correction_bias when has_correction_bias=True must fail closed (never substitute wo_tmp_off).
    with pytest.raises(ValueError, match="correction_bias"):
        runner(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=None,
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
        )

    # 1b) Omitting next_y_fp8 / next_y_sf_mma when emit_next_mxfp8=True must fail closed
    #     (prevents scale_mma aliasing wo_tmp_off and overwriting y_pre_norm_off for H>=6144).
    with pytest.raises(ValueError, match="next_y_fp8, next_y_sf_rows, next_y_sf_mma"):
        runner(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            next_y_norm=next_y_norm,
            next_y_fp8=None,
            next_y_sf_rows=None,
            next_y_sf_mma=None,
            next_pre_mix=next_pre_mix,
        )

    # 2) All-zero router weights -> all-zero logits -> unnormalized softmax topk_weights == 0.0!
    zero_rw = torch.zeros_like(d["router_w"])
    runner(
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=zero_rw,
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize(device)
    work = scratch[runner.layout.sync_bytes :]
    y_ffn_norm = (
        work.narrow(0, runner.layout.y_ffn_norm_off, m * hidden_size * 2)
        .view(torch.bfloat16)
        .view(m, hidden_size)
    )
    got_w_zero = (
        work.narrow(0, runner.layout.topk_weights_off, m * top_k * 4)
        .view(torch.float32)
        .view(m, top_k)
    )
    _, ref_w_zero = _router_topk_ref(
        y_ffn_norm,
        zero_rw,
        top_k=top_k,
        score_func="softmax",
        renormalize=False,
        routed_scaling_factor=2.5,
        correction_bias=d["correction_bias"],
    )
    assert torch.all(got_w_zero == 0.0)
    assert torch.equal(got_w_zero, ref_w_zero)

    # 3) Non-zero router weights -> unnormalized softmax returns selected raw logits * 2.5!
    runner(
        attn_out=d["attn_out"],
        resid_in=d["resid_in"],
        resid_out=resid_out,
        w13_rp=d["w13_rp"],
        w13_sfb=d["w13_sfb"],
        alpha13=d["alpha13"],
        w2_rp=d["w2_rp"],
        w2_sfb=d["w2_sfb"],
        alpha2=d["alpha2"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_w=d["wo_a_w"],
        wo_a_s=d["wo_a_s"],
        wo_b_w=d["wo_b_w"],
        wo_b_s=d["wo_b_s"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize(device)
    got_ids = (
        work.narrow(0, runner.layout.topk_ids_off, m * top_k * 4)
        .view(torch.int32)
        .view(m, top_k)
    )
    got_w = (
        work.narrow(0, runner.layout.topk_weights_off, m * top_k * 4)
        .view(torch.float32)
        .view(m, top_k)
    )
    ref_ids, ref_w = _router_topk_ref(
        y_ffn_norm,
        d["router_w"],
        top_k=top_k,
        score_func="softmax",
        renormalize=False,
        routed_scaling_factor=2.5,
        correction_bias=d["correction_bias"],
    )
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_w, ref_w, rtol=1e-2, atol=2e-2)
