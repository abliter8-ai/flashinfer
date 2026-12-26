"""Bit-exact boundary & multi-GPU 3-stage PDL parity tests for TrellisMX P8 decode (TP1/TP3/TP4)."""

from __future__ import annotations

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
from b12x.decode import (
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    compile_trellismx_decode_post_ffn,
    compile_trellismx_decode_pre_ffn,
    decode_channel_sentinel_params,
    init_trellismx_decode_scratch,
    mhc_fn_sinkhorn_reference,
    mhc_post_contract_norm_reference,
    tile_ar_bank_geometry,
)
from b12x.decode._tile_ar import resolve_tile_ar_transport
from b12x.moe._shared.kernels.trellismx_boundary_fused import (
    fused_input_boundary_quantized,
)

from .test_w4a8_decode_layer import (
    _assert_close_cos,
    _free_port,
    _quantize_mxfp8_linear_weight,
)


def _make_random_p8_signs(
    *,
    hidden_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 1D FP16 [H] shared P8 sign vectors (gate_up_suh, down_svh) matching P8NativeTPMoE."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    gu_suh = torch.where(
        torch.rand((hidden_size,), generator=gen, device=device) > 0.5,
        torch.ones((hidden_size,), device=device, dtype=torch.float16),
        -torch.ones((hidden_size,), device=device, dtype=torch.float16),
    )
    dn_svh = torch.where(
        torch.rand((hidden_size,), generator=gen, device=device) > 0.5,
        torch.ones((hidden_size,), device=device, dtype=torch.float16),
        -torch.ones((hidden_size,), device=device, dtype=torch.float16),
    )
    return gu_suh, dn_svh


def _hadamard_ref(x: torch.Tensor, size: int) -> torch.Tensor:
    """Exact normalized Walsh-Hadamard transform of power-of-2 length `size` along last dim."""
    y = x.to(torch.float32).reshape(*x.shape[:-1], -1, size)
    n_stages = size.bit_length() - 1
    for stage in range(n_stages):
        step = 1 << stage
        y = y.reshape(*y.shape[:-1], -1, 2, step)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], -1, size)
    return (y * (float(size) ** -0.5)).reshape_as(x)


def _require_sm120(min_gpus: int = 1) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < min_gpus
        or torch.cuda.get_device_capability(0)[0] != 12
    ):
        pytest.skip(f"need >= {min_gpus} SM120/SM121 CUDA GPUs")


@pytest.mark.parametrize("p8_input_mode", ["1plane", "rp2"])
@pytest.mark.parametrize("m", [1, 4, 8])
def test_trellismx_stage1_p8_input_boundary_bit_exact(p8_input_mode: str, m: int):
    """Verify Stage-1 fused P8 input boundary (H512 -> suh -> H128 -> E4M3/UE8M0) matches reference."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden_size = 5120
    experts = 32
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    rp2_stride = 192 if p8_input_mode == "rp2" else 0

    gen = torch.Generator(device=device)
    gen.manual_seed(777 + m)

    attn_out = (
        torch.randn((m, local_groups * group_width), generator=gen, device=device)
        * 0.25
    ).to(torch.bfloat16)
    positions = torch.randint(
        0, 64, (m,), generator=gen, device=device, dtype=torch.int64
    )
    cos_sin = (
        torch.randn((128, 64), generator=gen, device=device, dtype=torch.float32) * 0.5
    )
    wo_a_w_l, wo_a_s_l = [], []
    for _ in range(local_groups):
        qw, sw, _ = _quantize_mxfp8_linear_weight(
            torch.randn((rank_dim, group_width), generator=gen, device=device) * 0.05
        )
        wo_a_w_l.append(qw)
        wo_a_s_l.append(sw)
    wo_a_w = torch.stack(wo_a_w_l, dim=0).contiguous()
    wo_a_s = torch.stack(wo_a_s_l, dim=0).contiguous()
    wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=gen, device=device
        )
        * 0.05
    )
    resid_in = (
        torch.randn((m, 4, hidden_size), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    attn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.05
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=gen, device=device) * 0.05
    ).to(torch.bfloat16)
    correction_bias = torch.randn((experts,), generator=gen, device=device) * 0.05
    gu_suh, _ = _make_random_p8_signs(hidden_size=hidden_size, device=device, seed=888)

    pre = compile_trellismx_decode_pre_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=16,
        p8_input_mode=p8_input_mode,
        rp2_stride=rp2_stride,
    )
    scratch = torch.empty((pre.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, pre.layout)

    total_rows_a = (2 * rp2_stride) if p8_input_mode == "rp2" else m
    p8_packed_a = torch.zeros(
        (total_rows_a, hidden_size), dtype=torch.uint8, device=device
    )
    p8_scale_flat = torch.zeros(
        (total_rows_a, hidden_size // 32), dtype=torch.uint8, device=device
    )

    topk_weights, topk_ids = pre(
        attn_out=attn_out,
        resid_in=resid_in,
        wo_a_w=wo_a_w,
        wo_a_s=wo_a_s,
        wo_b_w=wo_b_w,
        wo_b_s=wo_b_s,
        attn_fn=attn_fn,
        attn_scale=attn_scale,
        attn_bias=attn_bias,
        ffn_norm_w=ffn_norm_w,
        router_w=router_w,
        gate_up_suh=gu_suh,
        p8_packed_a=p8_packed_a,
        p8_scale_flat=p8_scale_flat,
        scratch=scratch,
        positions=positions,
        cos_sin=cos_sin,
        correction_bias=correction_bias,
    )
    torch.cuda.synchronize(device)
    assert topk_ids.shape == (m, top_k)
    assert topk_weights.shape == (m, top_k)

    # Read back y_ffn_norm from scratch and feed exact same (y_ffn_norm, gu_suh) into
    # b12x's fused_input_boundary_quantized to verify 0-ULP bit-exact P8 boundary!
    y_ffn_norm = (
        scratch.narrow(0, pre.layout.y_ffn_norm_off, m * hidden_size * 2)
        .view(torch.bfloat16)
        .reshape(m, hidden_size)
    )
    ref_q, ref_sf = fused_input_boundary_quantized(
        y_ffn_norm,
        gu_suh,
        hidden_size=hidden_size,
    )
    # Plane 0 (rows 0..m-1) must be 0-ULP BIT-EXACT in BOTH 1plane and rp2 modes!
    assert torch.equal(
        p8_scale_flat[:m], ref_sf.view(torch.uint8).reshape(m, hidden_size // 32)
    ), f"P8 input boundary scale_flat plane-0 mismatch ({p8_input_mode}, M={m})"
    assert torch.equal(
        p8_packed_a[:m], ref_q.view(torch.uint8).reshape(m, hidden_size)
    ), f"P8 input boundary packed_a plane-0 mismatch ({p8_input_mode}, M={m})"

    # In RP2 mode, verify plane 1 (rows rp2_stride .. rp2_stride+m-1) accurately reconstructs
    # the residual error x_true - deq(plane0) so combined (plane0 + plane1) hits cos > 0.99999!
    if p8_input_mode == "rp2":
        from b12x.moe._shared.kernels.trellismx_boundary_fused import K32_PERMUTATION

        perm = torch.tensor(K32_PERMUTATION, dtype=torch.int64, device=device)
        inv_perm = torch.argsort(perm)
        h_ref = _hadamard_ref(
            _hadamard_ref(y_ffn_norm.to(torch.float32), 512) * gu_suh.to(torch.float32),
            128,
        )
        # Dequantize plane 0 + plane 1 in K32_PERMUTATION order, then invert permutation.
        q0 = (
            p8_packed_a[:m]
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .reshape(m, -1, 32)
        )
        s0 = torch.pow(
            2.0, (p8_scale_flat[:m].to(torch.int32) - 127).to(torch.float32)
        ).unsqueeze(-1)
        q1 = (
            p8_packed_a[rp2_stride : rp2_stride + m]
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .reshape(m, -1, 32)
        )
        s1 = torch.pow(
            2.0,
            (p8_scale_flat[rp2_stride : rp2_stride + m].to(torch.int32) - 127).to(
                torch.float32
            ),
        ).unsqueeze(-1)
        recon_perm = q0 * s0 + q1 * s1
        recon = recon_perm[:, :, inv_perm].reshape(m, hidden_size)
        _assert_close_cos(
            recon, h_ref, label=f"P8 RP2 combined recon M={m}", min_cos=0.99999
        )


@pytest.mark.parametrize("fp16_route_output", [False, True])
@pytest.mark.parametrize(
    "world_size,inter_local,local_groups", [(1, 576, 2), (3, 768, 3), (4, 576, 2)]
)
def test_trellismx_stage3_post_ffn_parity(
    fp16_route_output: bool, world_size: int, inter_local: int, local_groups: int
):
    """Verify Stage-3 TrellisMXPostFfnKernel (Top-K + [H128*svh] + H512 + Tile MLP-AR + mHC)."""
    _require_sm120(world_size)

    if world_size == 1:
        _run_post_ffn_single_rank(fp16_route_output, inter_local, local_groups)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _free_port()
        mp.spawn(
            _post_ffn_tp_worker,
            args=(world_size, port, fp16_route_output, inter_local, local_groups, q),
            nprocs=world_size,
            join=True,
        )
        if not q.empty():
            rank, tb = q.get()
            pytest.fail(f"TrellisMX Stage-3 TP{world_size} rank {rank} failed:\n{tb}")


def _p8_route_reduce_ref(
    route_out: torch.Tensor,
    dn_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    fp16_route_output: bool,
) -> torch.Tensor:
    """Exact FP32 P8CoupledTopKSum reference matching _trellismx_output_h512_reduce_and_push_cta."""
    m, top_k = topk_ids.shape
    h = route_out.shape[-1]
    r_in = route_out.to(torch.float32).reshape(m, top_k, h)
    weighted = (r_in * topk_w.to(torch.float32).unsqueeze(-1)).sum(dim=1)  # [M, H]
    if fp16_route_output:
        weighted = _hadamard_ref(weighted, 128) * dn_svh.to(torch.float32)
    return _hadamard_ref(weighted, 512)


def _run_post_ffn_single_rank(
    fp16_route_output: bool, inter_local: int, local_groups: int
):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    m = 4
    hidden_size = 5120
    experts = 32
    top_k = 6
    gen = torch.Generator(device=device)
    gen.manual_seed(321)

    resid_mid = (
        torch.randn((m, 4, hidden_size), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    topk_ids = torch.randint(
        0, experts, (m, top_k), generator=gen, device=device, dtype=torch.int32
    )
    topk_w = torch.softmax(
        torch.randn((m, top_k), generator=gen, device=device), dim=-1
    )
    _, dn_svh = _make_random_p8_signs(hidden_size=hidden_size, device=device, seed=432)
    route_f32 = (
        torch.randn((m * top_k, hidden_size), generator=gen, device=device) * 0.25
    )
    route_out = route_f32.to(torch.float16) if fp16_route_output else route_f32
    ffn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.05
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)

    post = compile_trellismx_decode_post_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=1024,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=16,
        fp16_route_output=fp16_route_output,
    )
    scratch = torch.empty((post.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, post.layout)
    resid_out = torch.empty_like(resid_mid)
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_y_sf_mma = torch.empty((128 * 160,), dtype=torch.uint8, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    scratch.narrow(0, post.layout.resid_mid_off, resid_mid.numel() * 2).view(
        torch.bfloat16
    ).copy_(resid_mid.reshape(-1))
    scratch.narrow(0, post.layout.topk_ids_off, topk_ids.numel() * 4).view(
        torch.int32
    ).copy_(topk_ids.reshape(-1))
    scratch.narrow(0, post.layout.topk_weights_off, topk_w.numel() * 4).view(
        torch.float32
    ).copy_(topk_w.reshape(-1))
    post(
        route_output=route_out,
        down_svh=dn_svh,
        resid_out=resid_out,
        scratch=scratch,
        rows=m,
        ffn_fn=ffn_fn,
        ffn_scale=ffn_scale,
        ffn_bias=ffn_bias,
        next_norm_w=next_norm_w,
        next_y_norm=next_y_norm,
        next_y_fp8=next_y_fp8,
        next_y_sf_rows=next_y_sf_rows,
        next_y_sf_mma=next_y_sf_mma,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)

    mlp_ref = _p8_route_reduce_ref(
        route_out, dn_svh, topk_ids, topk_w, fp16_route_output=fp16_route_output
    )
    next_pre_ref, ffn_post_ref, ffn_comb_ref = mhc_fn_sinkhorn_reference(
        resid_mid, ffn_fn, ffn_scale, ffn_bias
    )
    post_ref = mhc_post_contract_norm_reference(
        mlp_ref.to(torch.bfloat16),
        resid_mid,
        ffn_post_ref,
        ffn_comb_ref,
        next_pre_ref,
        next_norm_w,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    _assert_close_cos(
        resid_out,
        post_ref["resid_out"],
        label="TrellisMX Stage3 TP1 resid_out",
        min_cos=0.99999,
    )
    _assert_close_cos(
        next_y_norm,
        post_ref["y_norm"],
        label="TrellisMX Stage3 TP1 next_y_norm",
        min_cos=0.99999,
    )


def _post_ffn_tp_worker(
    rank: int,
    world_size: int,
    port: int,
    fp16_route_output: bool,
    inter_local: int,
    local_groups: int,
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
            timeout=timedelta(seconds=180),
        )
        pg = dist.group.WORLD
        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=pg, device=device, max_size=8 * 1024 * 1024
        )
        m = 4
        hidden_size = 5120
        experts = 32
        top_k = 6

        g_sh = torch.Generator(device=device)
        g_sh.manual_seed(555)
        g_rk = torch.Generator(device=device)
        g_rk.manual_seed(900 + rank * 41)

        resid_mid = (
            torch.randn((m, 4, hidden_size), generator=g_sh, device=device) * 0.25
        ).to(torch.bfloat16)
        topk_ids = torch.randint(
            0, experts, (m, top_k), generator=g_sh, device=device, dtype=torch.int32
        )
        topk_w = torch.softmax(
            torch.randn((m, top_k), generator=g_sh, device=device), dim=-1
        )
        _, dn_svh = _make_random_p8_signs(
            hidden_size=hidden_size, device=device, seed=666 + rank
        )
        route_f32 = (
            torch.randn((m * top_k, hidden_size), generator=g_rk, device=device) * 0.25
        )
        route_out = route_f32.to(torch.float16) if fp16_route_output else route_f32
        ffn_fn = (
            torch.randn((24, 4 * hidden_size), generator=g_sh, device=device) * 0.05
        )
        ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
        ffn_bias = torch.randn((24,), generator=g_sh, device=device) * 0.1
        next_norm_w = (
            1.0 + torch.randn((hidden_size,), generator=g_sh, device=device) * 0.1
        ).to(torch.bfloat16)

        transport, eff_wire = resolve_tile_ar_transport(m, world_size)
        peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
            decode_channel_sentinel_params(channel, capturing=True)
        )
        num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
            16, hidden_size, shard_packs, two_shot=(transport == "rsag")
        )
        post = compile_trellismx_decode_post_ffn(
            rank,
            hidden_size=hidden_size,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=1024,
            shared_inter=0,
            world_size=world_size,
            rank=rank,
            max_tokens=16,
            fp16_route_output=fp16_route_output,
            transport=transport,
            wire_mode=eff_wire,
            device_slot_selection=dev_slot,
            slot_bias=slot_bias,
            num_banks=num_banks,
        )
        scratch = torch.empty(
            (post.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        init_trellismx_decode_scratch(scratch, post.layout)
        resid_out = torch.empty_like(resid_mid)
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
        next_y_sf_rows = torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_y_sf_mma = torch.empty((128 * 160,), dtype=torch.uint8, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

        scratch.narrow(0, post.layout.resid_mid_off, resid_mid.numel() * 2).view(
            torch.bfloat16
        ).copy_(resid_mid.reshape(-1))
        scratch.narrow(0, post.layout.topk_ids_off, topk_ids.numel() * 4).view(
            torch.int32
        ).copy_(topk_ids.reshape(-1))
        scratch.narrow(0, post.layout.topk_weights_off, topk_w.numel() * 4).view(
            torch.float32
        ).copy_(topk_w.reshape(-1))
        post(
            route_output=route_out,
            down_svh=dn_svh,
            resid_out=resid_out,
            scratch=scratch,
            rows=m,
            ffn_fn=ffn_fn,
            ffn_scale=ffn_scale,
            ffn_bias=ffn_bias,
            next_norm_w=next_norm_w,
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
        )
        torch.cuda.synchronize(device)
        dist.barrier()

        # Verify 0-ULP cross-rank bit-identity!
        all_res = [torch.empty_like(resid_out) for _ in range(world_size)]
        all_yn = [torch.empty_like(next_y_norm) for _ in range(world_size)]
        dist.all_gather(all_res, resid_out)
        dist.all_gather(all_yn, next_y_norm)
        for r in range(1, world_size):
            assert torch.equal(
                all_res[r].view(torch.uint16), all_res[0].view(torch.uint16)
            )
            assert torch.equal(
                all_yn[r].view(torch.uint16), all_yn[0].view(torch.uint16)
            )

        # Reference check on rank 0.
        all_route = [torch.empty_like(route_out) for _ in range(world_size)]
        all_svh = [torch.empty_like(dn_svh) for _ in range(world_size)]
        dist.all_gather(all_route, route_out)
        dist.all_gather(all_svh, dn_svh)
        if rank == 0:
            mlp_sum = torch.zeros((m, hidden_size), dtype=torch.float32, device=device)
            for r in range(world_size):
                local_m = _p8_route_reduce_ref(
                    all_route[r],
                    all_svh[r],
                    topk_ids,
                    topk_w,
                    fp16_route_output=fp16_route_output,
                )
                mlp_sum += local_m.to(torch.bfloat16).to(torch.float32)
            next_pre_ref, ffn_post_ref, ffn_comb_ref = mhc_fn_sinkhorn_reference(
                resid_mid, ffn_fn, ffn_scale, ffn_bias
            )
            post_ref = mhc_post_contract_norm_reference(
                mlp_sum.to(torch.bfloat16),
                resid_mid,
                ffn_post_ref,
                ffn_comb_ref,
                next_pre_ref,
                next_norm_w,
                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
            )
            _assert_close_cos(
                resid_out,
                post_ref["resid_out"],
                label=f"TrellisMX Stage3 TP{world_size} fp16={fp16_route_output} resid_out",
                min_cos=0.99999,
            )
            _assert_close_cos(
                next_y_norm,
                post_ref["y_norm"],
                label=f"TrellisMX Stage3 TP{world_size} fp16={fp16_route_output} next_y_norm",
                min_cos=0.99999,
            )

        channel.close()
        dist.destroy_process_group()
    except BaseException:  # pragma: no cover
        import traceback

        err_queue.put((rank, traceback.format_exc()))
        raise


def _trellismx_3stage_e2e_worker(
    rank: int,
    world_size: int,
    port: int,
    inter_local: int,
    local_groups: int,
    err_queue,
):
    """End-to-end 3-stage PDL test: Pre-FFN -> P8NativeTPMoE(prepacked_input=True) -> Post-FFN."""
    try:
        from b12x.moe._shared.p8.options import P8RuntimeOptions
        from b12x.moe._shared.p8.p8_native_kernel import (
            P8NativeTPMoE,
            P8TensorSource,
            compile_p8_programs,
        )
        from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
        from tests.experimental.b12x.moe.test_trellismx_p8_external_pool import (
            _encode_row_base_csf,
            _synthetic_per_expert_v2_sidecar,
        )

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
        m = 4
        hidden_size = 5120
        experts = 16
        top_k = 6
        rank_dim = 1024
        group_width = 4096
        active_wo_groups = 2 if (world_size == 3 and rank == 2) else local_groups

        tensors, meta = _synthetic_per_expert_v2_sidecar(
            experts=experts,
            hidden=hidden_size,
            intermediate=inter_local,
            world_size=world_size,
            rank=rank,
            seed=1000 + rank * 19,
        )
        # Re-scale UE8M0 exponents to realistic H=5120 magnitudes (avoid FP16 overflow on random streams).
        g_cpu = torch.Generator(device="cpu").manual_seed(2000 + rank * 19)
        w13_sc = torch.randint(
            115,
            121,
            (experts, 2 * inter_local, hidden_size // 32),
            generator=g_cpu,
            dtype=torch.int32,
        ).to(torch.uint8)
        w2_sc = torch.randint(
            115,
            121,
            (experts, hidden_size, inter_local // 32),
            generator=g_cpu,
            dtype=torch.int32,
        ).to(torch.uint8)
        w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_sc)
        w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_sc)
        tensors["w13_scale_csf_base"] = w13_rb
        tensors["w13_scale_csf_bitplane"] = w13_bp
        tensors["w13_scale_csf_exceptions"] = w13_ex
        tensors["w13_scale_csf_exc_index"] = w13_ei
        tensors["w2_scale_csf_base"] = w2_rb
        tensors["w2_scale_csf_bitplane"] = w2_bp
        tensors["w2_scale_csf_exceptions"] = w2_ex
        tensors["w2_scale_csf_exc_index"] = w2_ei
        meta["sha256_w13_scale_ue8m0"] = tensor_sha256(w13_sc)
        meta["sha256_w2_scale_ue8m0"] = tensor_sha256(w2_sc)
        p8_rt = P8NativeTPMoE(
            P8TensorSource(tensors, meta),
            layer=0,
            tp_rank=rank,
            world_size=world_size,
            device=device,
            topk=top_k,
            hidden=hidden_size,
            intermediate=inter_local,
            options=P8RuntimeOptions(
                compact_scale_storage=True,
                compact_input_storage=True,
                csf_inline_scales=(inter_local % 128 == 0),
                small_m_scheduler=(inter_local % 128 == 0),
            ),
        )
        p8_spec = p8_rt.launch_spec()
        p8_rt.install_compiled_programs(compile_p8_programs(p8_spec, m, rank), m)
        p8_scratch = torch.empty(
            p8_rt.scratch_specs(device, m)[0].nbytes, dtype=torch.uint8, device=device
        )
        views = p8_rt.scratch_views(m, p8_scratch)
        assert views["supports_prepacked_input"] is True

        g_sh = torch.Generator(device=device)
        g_sh.manual_seed(2026)
        g_rk = torch.Generator(device=device)
        g_rk.manual_seed(3030 + rank * 37)

        resid_in = (
            torch.randn((m, 4, hidden_size), generator=g_sh, device=device) * 0.25
        ).to(torch.bfloat16)
        positions = torch.randint(
            0, 64, (m,), generator=g_sh, device=device, dtype=torch.int64
        )
        cos_sin = (
            torch.randn((128, 64), generator=g_sh, device=device, dtype=torch.float32)
            * 0.5
        )
        attn_out = (
            torch.randn((m, local_groups * group_width), generator=g_rk, device=device)
            * 0.25
        ).to(torch.bfloat16)
        wo_a_w_l, wo_a_s_l = [], []
        for g_i in range(local_groups):
            w_f = (
                torch.randn((rank_dim, group_width), generator=g_rk, device=device)
                * 0.05
            )
            if g_i >= active_wo_groups:
                w_f.fill_(100.0)  # Poison TP3 Rank-2 padded group!
            qw, sw, _ = _quantize_mxfp8_linear_weight(w_f)
            wo_a_w_l.append(qw)
            wo_a_s_l.append(sw)
        wo_a_w = torch.stack(wo_a_w_l, dim=0).contiguous()
        wo_a_s = torch.stack(wo_a_s_l, dim=0).contiguous()
        wo_b_f = (
            torch.randn(
                (hidden_size, local_groups * rank_dim), generator=g_rk, device=device
            )
            * 0.05
        )
        if active_wo_groups < local_groups:
            wo_b_f[:, active_wo_groups * rank_dim :].fill_(100.0)
        wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(wo_b_f)
        attn_fn = (
            torch.randn((24, 4 * hidden_size), generator=g_sh, device=device) * 0.05
        )
        attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
        attn_bias = torch.randn((24,), generator=g_sh, device=device) * 0.1
        ffn_norm_w = (
            1.0 + torch.randn((hidden_size,), generator=g_sh, device=device) * 0.1
        ).to(torch.bfloat16)
        ffn_fn = (
            torch.randn((24, 4 * hidden_size), generator=g_sh, device=device) * 0.05
        )
        ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
        ffn_bias = torch.randn((24,), generator=g_sh, device=device) * 0.1
        next_norm_w = (
            1.0 + torch.randn((hidden_size,), generator=g_sh, device=device) * 0.1
        ).to(torch.bfloat16)
        router_w = (
            torch.randn((experts, hidden_size), generator=g_sh, device=device) * 0.05
        ).to(torch.bfloat16)
        correction_bias = torch.randn((experts,), generator=g_sh, device=device) * 0.05

        transport, eff_wire = resolve_tile_ar_transport(m, world_size)
        peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
            decode_channel_sentinel_params(channel, capturing=True)
        )
        num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
            16, hidden_size, shard_packs, two_shot=(transport == "rsag")
        )
        pre = compile_trellismx_decode_pre_ffn(
            rank,
            hidden_size=hidden_size,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=0,
            world_size=world_size,
            rank=rank,
            max_tokens=16,
            transport=transport,
            wire_mode=eff_wire,
            p8_input_mode=str(views["p8_input_mode"]),
            rp2_stride=int(views["rp2_stride"]),
            device_slot_selection=dev_slot,
            slot_bias=slot_bias,
            num_banks=num_banks,
        )
        post = compile_trellismx_decode_post_ffn(
            rank,
            hidden_size=hidden_size,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            shared_inter=0,
            world_size=world_size,
            rank=rank,
            max_tokens=16,
            fp16_route_output=bool(views["fp16_route_output"]),
            transport=transport,
            wire_mode=eff_wire,
            device_slot_selection=dev_slot,
            slot_bias=slot_bias,
            num_banks=num_banks,
        )
        scratch = torch.empty(
            (pre.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        init_trellismx_decode_scratch(scratch, pre.layout)
        resid_out = torch.empty_like(resid_in)
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
        next_y_sf_rows = torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_y_sf_mma = torch.empty((128 * 160,), dtype=torch.uint8, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

        # Stage 1 -> Stage 2 (P8 prepacked_input=True!) -> Stage 3!
        topk_w, topk_ids = pre(
            attn_out=attn_out,
            resid_in=resid_in,
            wo_a_w=wo_a_w,
            wo_a_s=wo_a_s,
            wo_b_w=wo_b_w,
            wo_b_s=wo_b_s,
            attn_fn=attn_fn,
            attn_scale=attn_scale,
            attn_bias=attn_bias,
            ffn_norm_w=ffn_norm_w,
            router_w=router_w,
            gate_up_suh=views["gate_up_suh"],
            p8_packed_a=views["packed_a"],
            p8_scale_flat=views["scale_flat"],
            scratch=scratch,
            positions=positions,
            cos_sin=cos_sin,
            correction_bias=correction_bias,
            peer_table_address=peer_tbl,
            signal_table_address=sig_tbl,
            shard_packs=shard_packs,
            region_packs=region_packs,
            bank_stride_packs=bank_stride,
            ag_off_packs=ag_off,
            active_wo_groups=active_wo_groups,
        )
        route_out, _ = p8_rt.run_routed_fc1_fc2(
            topk_w,
            topk_ids,
            scratch=p8_scratch,
            prepacked_input=True,
        )
        post(
            route_output=route_out,
            down_svh=views["down_svh"],
            resid_out=resid_out,
            scratch=scratch,
            rows=m,
            ffn_fn=ffn_fn,
            ffn_scale=ffn_scale,
            ffn_bias=ffn_bias,
            next_norm_w=next_norm_w,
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
        )
        torch.cuda.synchronize(device)
        dist.barrier()

        # Verify 0-ULP cross-rank bit-identity across ALL ranks!
        all_res = [torch.empty_like(resid_out) for _ in range(world_size)]
        all_yn = [torch.empty_like(next_y_norm) for _ in range(world_size)]
        dist.all_gather(all_res, resid_out)
        dist.all_gather(all_yn, next_y_norm)
        for r in range(1, world_size):
            assert torch.equal(
                all_res[r].view(torch.uint16), all_res[0].view(torch.uint16)
            )
            assert torch.equal(
                all_yn[r].view(torch.uint16), all_yn[0].view(torch.uint16)
            )

        # Compare Stage 2+3 against standalone P8NativeTPMoE.run(y_ffn_norm, topk_w, topk_ids)!
        y_ffn_norm = (
            scratch.narrow(0, pre.layout.y_ffn_norm_off, m * hidden_size * 2)
            .view(torch.bfloat16)
            .reshape(m, hidden_size)
            .clone()
        )
        resid_mid = (
            scratch.narrow(0, pre.layout.resid_mid_off, m * 4 * hidden_size * 2)
            .view(torch.bfloat16)
            .reshape(m, 4, hidden_size)
            .clone()
        )
        p8_ref_local = torch.empty(
            (m, hidden_size), dtype=torch.bfloat16, device=device
        )
        p8_rt(
            y_ffn_norm,
            topk_w.clone(),
            topk_ids.clone(),
            p8_ref_local,
            scratch=p8_scratch,
        )
        torch.cuda.synchronize(device)
        all_p8_ref = [torch.empty_like(p8_ref_local) for _ in range(world_size)]
        dist.all_gather(all_p8_ref, p8_ref_local)
        if rank == 0:
            mlp_ref = sum(t.to(torch.float32) for t in all_p8_ref).to(torch.bfloat16)
            next_pre_ref, ffn_post_ref, ffn_comb_ref = mhc_fn_sinkhorn_reference(
                resid_mid, ffn_fn, ffn_scale, ffn_bias
            )
            post_ref = mhc_post_contract_norm_reference(
                mlp_ref,
                resid_mid,
                ffn_post_ref,
                ffn_comb_ref,
                next_pre_ref,
                next_norm_w,
                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
            )
            _assert_close_cos(
                resid_out,
                post_ref["resid_out"],
                label=f"TrellisMX 3-Stage E2E TP{world_size} resid_out",
                min_cos=0.9999,
            )
            _assert_close_cos(
                next_y_norm,
                post_ref["y_norm"],
                label=f"TrellisMX 3-Stage E2E TP{world_size} next_y_norm",
                min_cos=0.9999,
            )

        channel.close()
        dist.destroy_process_group()
    except BaseException:  # pragma: no cover
        import traceback

        err_queue.put((rank, traceback.format_exc()))
        raise


@pytest.mark.parametrize(
    "world_size,inter_local,local_groups",
    [(2, 1152, 4), (3, 768, 3), (4, 576, 2)],
)
def test_trellismx_end_to_end_3stage_pdl_tp3_tp4(
    world_size: int, inter_local: int, local_groups: int
):
    """Full 3-stage PDL parity (Pre-FFN -> P8NativeTPMoE(prepacked_input=True) -> Post-FFN)."""
    _require_sm120(world_size)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    mp.spawn(
        _trellismx_3stage_e2e_worker,
        args=(world_size, port, inter_local, local_groups, q),
        nprocs=world_size,
        join=True,
    )
    if not q.empty():
        rank, tb = q.get()
        pytest.fail(f"TrellisMX 3-Stage E2E TP{world_size} rank {rank} failed:\n{tb}")


@pytest.mark.parametrize(
    "max_tokens,m,fn_is_bf16",
    [
        (16, 8, False),
        (16, 16, False),
        (64, 64, True),
    ],
)
def test_trellismx_post_ffn_smem_bounds_smallm_and_midm(
    max_tokens: int, m: int, fn_is_bf16: bool
):
    """Regression: PostFfn mhc_background_fn_sinkhorn_cta must not overwrite smem_flag or OOB SMEM."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    hidden_size, experts, top_k = 5120, 32, 6
    gen = torch.Generator(device=device)
    gen.manual_seed(900 + m + int(fn_is_bf16))

    resid_mid = (
        torch.randn((m, 4, hidden_size), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    topk_ids = torch.randint(
        0, experts, (m, top_k), generator=gen, device=device, dtype=torch.int32
    )
    topk_w = torch.softmax(
        torch.randn((m, top_k), generator=gen, device=device), dim=-1
    )
    _, dn_svh = _make_random_p8_signs(hidden_size=hidden_size, device=device, seed=911)
    route_out = (
        torch.randn((m * top_k, hidden_size), generator=gen, device=device) * 0.25
    )
    ffn_fn = (
        torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.05
    ).to(torch.bfloat16 if fn_is_bf16 else torch.float32)
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)

    post = compile_trellismx_decode_post_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=2,
        rank_dim=1024,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        fn_is_bf16=fn_is_bf16,
    )
    scratch = torch.empty((post.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, post.layout)
    resid_out = torch.empty_like(resid_mid)
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
    next_y_sf_rows = torch.empty(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    next_y_sf_mma = torch.empty(
        (((m + 127) // 128) * 128, 160), dtype=torch.uint8, device=device
    )
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

    scratch.narrow(0, post.layout.resid_mid_off, resid_mid.numel() * 2).view(
        torch.bfloat16
    ).copy_(resid_mid.reshape(-1))
    scratch.narrow(0, post.layout.topk_ids_off, topk_ids.numel() * 4).view(
        torch.int32
    ).copy_(topk_ids.reshape(-1))
    scratch.narrow(0, post.layout.topk_weights_off, topk_w.numel() * 4).view(
        torch.float32
    ).copy_(topk_w.reshape(-1))

    # Run 3 consecutive launches so any smem_flag[8]/epoch corruption would deadlock immediately.
    for _ in range(3):
        post(
            route_output=route_out,
            down_svh=dn_svh,
            resid_out=resid_out,
            scratch=scratch,
            rows=m,
            ffn_fn=ffn_fn,
            ffn_scale=ffn_scale,
            ffn_bias=ffn_bias,
            next_norm_w=next_norm_w,
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
        )
    torch.cuda.synchronize(device)

    mlp_ref = _p8_route_reduce_ref(
        route_out, dn_svh, topk_ids, topk_w, fp16_route_output=False
    )
    next_pre_ref, ffn_post_ref, ffn_comb_ref = mhc_fn_sinkhorn_reference(
        resid_mid, ffn_fn.float(), ffn_scale, ffn_bias
    )
    post_ref = mhc_post_contract_norm_reference(
        mlp_ref.to(torch.bfloat16),
        resid_mid,
        ffn_post_ref,
        ffn_comb_ref,
        next_pre_ref,
        next_norm_w,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    _assert_close_cos(
        resid_out,
        post_ref["resid_out"],
        label=f"PostFfn SMEM guard m={m} bf16={fn_is_bf16} resid_out",
        min_cos=0.9999,
    )
    _assert_close_cos(
        next_y_norm,
        post_ref["y_norm"],
        label=f"PostFfn SMEM guard m={m} bf16={fn_is_bf16} next_y_norm",
        min_cos=0.9999,
    )


@pytest.mark.parametrize("experts", [32, 128])
@pytest.mark.parametrize("m", [9, 16])
def test_trellismx_pre_ffn_router_partials_smallm_overflow_guard(experts: int, m: int):
    """Regression: SmallM PreFfn rows=9..16 with router_split_k=20 must not overflow router_partials."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    hidden_size, top_k, local_groups, rank_dim, group_width = 5120, 6, 2, 1024, 4096
    gen = torch.Generator(device=device)
    gen.manual_seed(1200 + experts + m)

    attn_out = (
        torch.randn((m, local_groups * group_width), generator=gen, device=device) * 0.2
    ).to(torch.bfloat16)
    positions = torch.randint(
        0, 64, (m,), generator=gen, device=device, dtype=torch.int64
    )
    cos_sin = (
        torch.randn((128, 64), generator=gen, device=device, dtype=torch.float32) * 0.5
    )
    wo_a_w_l, wo_a_s_l = [], []
    for _ in range(local_groups):
        qw, sw, _ = _quantize_mxfp8_linear_weight(
            torch.randn((rank_dim, group_width), generator=gen, device=device) * 0.05
        )
        wo_a_w_l.append(qw)
        wo_a_s_l.append(sw)
    wo_a_w = torch.stack(wo_a_w_l, dim=0).contiguous()
    wo_a_s = torch.stack(wo_a_s_l, dim=0).contiguous()
    wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=gen, device=device
        )
        * 0.05
    )
    resid_in = (
        torch.randn((m, 4, hidden_size), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    attn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.05
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=gen, device=device) * 0.05
    ).to(torch.bfloat16)
    correction_bias = torch.randn((experts,), generator=gen, device=device) * 0.05
    gu_suh, _ = _make_random_p8_signs(hidden_size=hidden_size, device=device, seed=1234)

    pre = compile_trellismx_decode_pre_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=16,
    )
    post = compile_trellismx_decode_post_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=16,
    )
    assert pre.kernel.router_split_k == 20
    assert pre.layout == post.layout

    scratch = torch.empty((pre.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, pre.layout)
    p8_packed_a = torch.zeros((m, hidden_size // 4), dtype=torch.uint32, device=device)
    p8_scale_flat = torch.zeros(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )

    topk_w, topk_ids = pre(
        attn_out=attn_out,
        resid_in=resid_in,
        wo_a_w=wo_a_w,
        wo_a_s=wo_a_s,
        wo_b_w=wo_b_w,
        wo_b_s=wo_b_s,
        attn_fn=attn_fn,
        attn_scale=attn_scale,
        attn_bias=attn_bias,
        ffn_norm_w=ffn_norm_w,
        router_w=router_w,
        gate_up_suh=gu_suh,
        p8_packed_a=p8_packed_a,
        p8_scale_flat=p8_scale_flat,
        scratch=scratch,
        positions=positions,
        cos_sin=cos_sin,
        correction_bias=correction_bias,
    )
    torch.cuda.synchronize(device)

    assert not torch.isnan(topk_w).any()
    assert (topk_ids >= 0).all() and (topk_ids < experts).all()
    assert (topk_w > 0).all()
    # Verify bit-exact P8 input boundary against fused_input_boundary_quantized on y_ffn_norm.
    y_norm = (
        scratch.narrow(0, pre.layout.y_ffn_norm_off, m * hidden_size * 2)
        .view(torch.bfloat16)
        .view(m, hidden_size)
    )
    ref_a, ref_s = fused_input_boundary_quantized(
        y_norm, gu_suh, hidden_size=hidden_size
    )
    assert torch.equal(p8_packed_a.view(torch.uint8), ref_a.view(torch.uint8))
    assert torch.equal(p8_scale_flat.view(torch.uint8), ref_s.view(torch.uint8))


@pytest.mark.parametrize("m,shared_inter", [(4, 576), (16, 256)])
def test_trellismx_shared_expert_pre_and_post_parity_tp1(m: int, shared_inter: int):
    """Verify TrellisMX PreFfn (shared FC1 + SwiGLU) and PostFfn (shared Down + epilogue) with shared_inter > 0."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden_size = 5120
    experts = 32
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    max_tokens = 16
    gen = torch.Generator(device=device)
    gen.manual_seed(2400 + m + shared_inter)

    attn_out = (
        torch.randn((m, local_groups * group_width), generator=gen, device=device)
        * 0.15
    ).to(torch.bfloat16)
    positions = torch.randint(
        0, 64, (m,), generator=gen, device=device, dtype=torch.int64
    )
    cos_sin = (
        torch.randn((128, 64), generator=gen, device=device, dtype=torch.float32) * 0.5
    )
    wo_a_w_l, wo_a_s_l = [], []
    for _ in range(local_groups):
        qw, sw, _ = _quantize_mxfp8_linear_weight(
            torch.randn((rank_dim, group_width), generator=gen, device=device) * 0.04
        )
        wo_a_w_l.append(qw)
        wo_a_s_l.append(sw)
    wo_a_w = torch.stack(wo_a_w_l, dim=0).contiguous()
    wo_a_s = torch.stack(wo_a_s_l, dim=0).contiguous()
    wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=gen, device=device
        )
        * 0.04
    )
    resid_in = (
        torch.randn((m, 4, hidden_size), generator=gen, device=device) * 0.2
    ).to(torch.bfloat16)
    attn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.04
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    ffn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.04
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=gen, device=device) * 0.04
    ).to(torch.bfloat16)
    correction_bias = torch.randn((experts,), generator=gen, device=device) * 0.05
    sh_gu_w, sh_gu_s, sh_gu_dq = _quantize_mxfp8_linear_weight(
        torch.randn((2 * shared_inter, hidden_size), generator=gen, device=device)
        * 0.05
    )
    sh_dn_w, sh_dn_s, sh_dn_dq = _quantize_mxfp8_linear_weight(
        torch.randn((hidden_size, shared_inter), generator=gen, device=device) * 0.05
    )
    gu_suh, dn_svh = _make_random_p8_signs(
        hidden_size=hidden_size, device=device, seed=2500 + m
    )

    pre = compile_trellismx_decode_pre_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
    )
    post = compile_trellismx_decode_post_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        emit_next_mxfp8=False,
    )
    assert pre.layout == post.layout
    scratch = torch.empty((pre.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, pre.layout)
    p8_packed_a = torch.zeros((m, hidden_size), dtype=torch.uint8, device=device)
    p8_scale_flat = torch.zeros(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )

    topk_w, topk_ids = pre(
        attn_out=attn_out,
        resid_in=resid_in,
        wo_a_w=wo_a_w,
        wo_a_s=wo_a_s,
        wo_b_w=wo_b_w,
        wo_b_s=wo_b_s,
        attn_fn=attn_fn,
        attn_scale=attn_scale,
        attn_bias=attn_bias,
        ffn_norm_w=ffn_norm_w,
        router_w=router_w,
        gate_up_suh=gu_suh,
        p8_packed_a=p8_packed_a,
        p8_scale_flat=p8_scale_flat,
        scratch=scratch,
        positions=positions,
        cos_sin=cos_sin,
        correction_bias=correction_bias,
        sh_gu_w=sh_gu_w,
        sh_gu_s=sh_gu_s,
    )
    # Synthetic Stage-2 routed output [m, top_k, hidden_size] in FP32.
    route_output = (
        torch.randn(
            (m, top_k, hidden_size), generator=gen, device=device, dtype=torch.float32
        )
        * 0.1
    )
    resid_out = torch.empty_like(resid_in)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    post(
        route_output=route_output,
        down_svh=dn_svh,
        resid_out=resid_out,
        scratch=scratch,
        rows=m,
        sh_down_w=sh_dn_w,
        sh_down_s=sh_dn_s,
        ffn_fn=ffn_fn,
        ffn_scale=ffn_scale,
        ffn_bias=ffn_bias,
        next_norm_w=next_norm_w,
        next_y_norm=next_y_norm,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)

    # Exact reference from PreFfn's y_ffn_norm & post-attn resid_mid (stored in scratch).
    # Note: PreFfn stores shared_inter in packed MXFP8 (fp8 + ue8m0) layout for PostFfn's
    # MXFP8 QMMA shared-down kernel, so verify end-to-end PreFfn+PostFfn parity on
    # resid_out and next_y_norm (plus verify shared-expert contribution is non-trivial).
    y_norm = (
        scratch.narrow(0, pre.layout.y_ffn_norm_off, m * hidden_size * 2)
        .view(torch.bfloat16)
        .reshape(m, hidden_size)
    )
    gate_ref = y_norm.float() @ sh_gu_dq[:shared_inter].float().T
    up_ref = y_norm.float() @ sh_gu_dq[shared_inter:].float().T
    sh_inter_ref = torch.nn.functional.silu(gate_ref) * up_ref
    sh_down_ref = sh_inter_ref @ sh_dn_dq.float().T
    routed_h = _p8_route_reduce_ref(
        route_output, dn_svh, topk_ids, topk_w, fp16_route_output=False
    )
    mlp_ref = routed_h + sh_down_ref
    # Ensure shared-expert signal is non-trivial so a zeroed shared path would fail cosine parity.
    assert sh_down_ref.norm().item() > 0.25 * routed_h.norm().item()
    resid_mid = (
        scratch.narrow(0, pre.layout.resid_mid_off, m * 4 * hidden_size * 2)
        .view(torch.bfloat16)
        .reshape(m, 4, hidden_size)
    )
    ffn_pre, ffn_post, ffn_comb = mhc_fn_sinkhorn_reference(
        resid_mid, ffn_fn, ffn_scale, ffn_bias
    )
    post_ref = mhc_post_contract_norm_reference(
        mlp_ref.to(torch.bfloat16),
        resid_mid,
        ffn_post,
        ffn_comb,
        ffn_pre,
        next_norm_w,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    _assert_close_cos(
        resid_out.float(),
        post_ref["resid_out"].float(),
        label=f"TrellisMX PostFfn resid_out M={m} sh={shared_inter}",
        min_cos=0.994,
    )
    _assert_close_cos(
        next_y_norm.float(),
        post_ref["y_norm"].float(),
        label=f"TrellisMX PostFfn next_y_norm M={m} sh={shared_inter}",
        min_cos=0.994,
    )


def test_trellismx_prepared_api_non_current_stream_and_metadata_guards() -> None:
    """Verify run_trellismx_decode_layer unifies non-current stream, guards P8 metadata, and skips m=0."""
    _require_sm120()
    from b12x.decode import (
        DecodeLayerConfig,
        DecodeLayerQuery,
        plan_decode_layer,
        run_trellismx_decode_layer,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    hidden_size, experts, top_k = 5120, 32, 6
    local_groups, rank_dim, group_width, max_tokens, m = 2, 1024, 4096, 16, 4
    gen = torch.Generator(device=device)
    gen.manual_seed(20261225)

    attn_out = (
        torch.randn((m, local_groups * group_width), generator=gen, device=device)
        * 0.15
    ).to(torch.bfloat16)
    positions = torch.randint(
        0, 64, (m,), generator=gen, device=device, dtype=torch.int64
    )
    cos_sin = (
        torch.randn((128, 64), generator=gen, device=device, dtype=torch.float32) * 0.5
    )
    wo_a_w_l, wo_a_s_l = [], []
    for _ in range(local_groups):
        qw, sw, _ = _quantize_mxfp8_linear_weight(
            torch.randn((rank_dim, group_width), generator=gen, device=device) * 0.04
        )
        wo_a_w_l.append(qw)
        wo_a_s_l.append(sw)
    wo_a_w = torch.stack(wo_a_w_l, dim=0).contiguous()
    wo_a_s = torch.stack(wo_a_s_l, dim=0).contiguous()
    wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=gen, device=device
        )
        * 0.04
    )
    resid_in = (
        torch.randn((m, 4, hidden_size), generator=gen, device=device) * 0.2
    ).to(torch.bfloat16)
    attn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.04
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    ffn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.04
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=gen, device=device) * 0.04
    ).to(torch.bfloat16)
    correction_bias = torch.randn((experts,), generator=gen, device=device) * 0.05
    gu_suh, dn_svh = _make_random_p8_signs(
        hidden_size=hidden_size, device=device, seed=2601
    )
    p8_packed_a = torch.empty(
        (max_tokens, hidden_size), dtype=torch.uint8, device=device
    )
    p8_scale_flat = torch.empty(
        (max_tokens, hidden_size // 32), dtype=torch.uint8, device=device
    )
    route_fp32 = (
        torch.randn(
            (m, top_k, hidden_size), generator=gen, device=device, dtype=torch.float32
        )
        * 0.1
    )

    query = DecodeLayerQuery(
        backend="trellismx_p8",
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        p8_input_mode="1plane",
        rp2_stride=0,
        fp16_route_output=False,
        emit_next_mxfp8=False,
    )
    plan = plan_decode_layer(
        query, override=DecodeLayerConfig(transport="bypass", use_pdl=False)
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="trellismx-stream-and-guards",
                    prepare_call=lambda _state: PreparedCall(run=lambda: None),
                ),
            )
        )
        session.freeze()
        state = plan._prepared.state
        scratch = torch.empty(
            (state.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        init_trellismx_decode_scratch(scratch, state.layout)
        p8_scratch = torch.empty((16,), dtype=torch.uint8, device=device)
        resid_out = torch.empty_like(resid_in)
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)

        stage2_streams: list[int] = []
        stage2_fp16 = {"value": False}

        class _StreamCheckingP8:
            def scratch_views(self, tokens, _sc, config=None):
                assert tokens > 0, "m=0 must return before scratch_views"
                return {
                    "packed_a": p8_packed_a,
                    "scale_flat": p8_scale_flat,
                    "route_output": route_fp32,
                    "fp16_route_output": stage2_fp16["value"],
                    "p8_input_mode": "1plane",
                    "rp2_stride": 0,
                    "supports_prepacked_input": True,
                    "gate_up_suh": gu_suh,
                    "down_svh": dn_svh,
                }

            def run_routed_fc1_fc2(
                self,
                topk_weights,
                topk_ids,
                *,
                scratch,
                config=None,
                prepacked_input=True,
            ):
                stage2_streams.append(
                    int(torch.cuda.current_stream(device).cuda_stream)
                )
                # Touch Stage-1 outputs on the active stream to confirm stream ordering.
                out = route_fp32 + (topk_weights.sum() * 0.0)
                return out, stage2_fp16["value"]

        p8_stub = _StreamCheckingP8()
        pre_kw = dict(
            attn_out=attn_out,
            wo_a_w=wo_a_w,
            wo_a_s=wo_a_s,
            wo_b_w=wo_b_w,
            wo_b_s=wo_b_s,
            attn_fn=attn_fn,
            attn_scale=attn_scale,
            attn_bias=attn_bias,
            ffn_norm_w=ffn_norm_w,
            router_w=router_w,
            positions=positions,
            cos_sin=cos_sin,
            correction_bias=correction_bias,
        )
        post_kw = dict(
            ffn_fn=ffn_fn,
            ffn_scale=ffn_scale,
            ffn_bias=ffn_bias,
            next_norm_w=next_norm_w,
            next_y_norm=next_y_norm,
            next_pre_mix=next_pre_mix,
        )

        # 1) Empty batch (m == 0) is a clean no-op and never invokes scratch_views(0, ...).
        run_trellismx_decode_layer(
            plan,
            p8_moe=p8_stub,
            p8_scratch=p8_scratch,
            scratch=scratch,
            resid_in=resid_in[:0],
            resid_out=resid_out[:0],
            pre_kwargs=pre_kw,
            post_kwargs=post_kw,
        )
        assert stage2_streams == []

        # 2) Live fp16_route_output mismatch rejects before Stage 1 launches.
        stage2_fp16["value"] = True
        with pytest.raises(ValueError, match="fp16_route_output"):
            run_trellismx_decode_layer(
                plan,
                p8_moe=p8_stub,
                p8_scratch=p8_scratch,
                scratch=scratch,
                resid_in=resid_in,
                resid_out=resid_out,
                pre_kwargs=pre_kw,
                post_kwargs=post_kw,
            )
        assert stage2_streams == []
        stage2_fp16["value"] = False

        # 3) Non-current nonblocking stream runs all 3 stages on that exact stream with finite output.
        nonblocking_stream = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        run_trellismx_decode_layer(
            plan,
            p8_moe=p8_stub,
            p8_scratch=p8_scratch,
            scratch=scratch,
            resid_in=resid_in,
            resid_out=resid_out,
            stream=nonblocking_stream,
            pre_kwargs=pre_kw,
            post_kwargs=post_kw,
        )
        nonblocking_stream.synchronize()
        assert stage2_streams == [int(nonblocking_stream.cuda_stream)]
        assert torch.isfinite(resid_out).all()
        assert torch.isfinite(next_y_norm).all()
        assert resid_out.float().abs().max().item() > 1e-2
        ref_res = resid_out.clone()
        ref_yn = next_y_norm.clone()

        # 4) Integer stream=0 resolves to torch.cuda.default_stream(device) (NEVER ExternalStream(0)!)
        #    and keeps all 3 stages ordered on the default stream with bit-exact output.
        stage2_streams.clear()
        resid_out.zero_()
        next_y_norm.zero_()
        with torch.cuda.stream(nonblocking_stream):
            run_trellismx_decode_layer(
                plan,
                p8_moe=p8_stub,
                p8_scratch=p8_scratch,
                scratch=scratch,
                resid_in=resid_in,
                resid_out=resid_out,
                stream=0,
                pre_kwargs=pre_kw,
                post_kwargs=post_kw,
            )
        torch.cuda.default_stream(device).synchronize()
        assert stage2_streams == [int(torch.cuda.default_stream(device).cuda_stream)]
        assert torch.equal(resid_out.view(torch.uint16), ref_res.view(torch.uint16))
        assert torch.equal(next_y_norm.view(torch.uint16), ref_yn.view(torch.uint16))

        # 5) Undersized p8_scale_flat (and p8_packed_a) and omitted required tensors fail closed.
        with pytest.raises(ValueError, match="p8_scale_flat"):
            state.runner(
                resid_in=resid_in,
                gate_up_suh=gu_suh,
                p8_packed_a=p8_packed_a,
                p8_scale_flat=p8_scale_flat[:, :1].contiguous(),
                scratch=scratch,
                **pre_kw,
            )
        bad_pre_kw = dict(pre_kw)
        bad_pre_kw["correction_bias"] = None
        with pytest.raises(ValueError, match="correction_bias"):
            state.runner(
                resid_in=resid_in,
                gate_up_suh=gu_suh,
                p8_packed_a=p8_packed_a,
                p8_scale_flat=p8_scale_flat,
                scratch=scratch,
                **bad_pre_kw,
            )


def test_trellismx_rp2_undersized_p8_scale_flat_rejected():
    """Standalone TrellisMXPreFfnKernel RP2 runner rejects undersized p8_scale_flat before launch."""
    _require_sm120()
    device = torch.device("cuda:0")
    hidden_size, experts, top_k = 1024, 32, 4
    m, max_tokens, rp2_stride = 4, 8, 16
    local_groups, rank_dim, group_width = 1, 128, 512

    pre = compile_trellismx_decode_pre_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        p8_input_mode="rp2",
        rp2_stride=rp2_stride,
    )
    scratch = torch.empty((pre.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, pre.layout)
    full_rows = rp2_stride + m
    common = dict(
        attn_out=torch.zeros(
            (m, local_groups * group_width), dtype=torch.bfloat16, device=device
        ),
        resid_in=torch.zeros((m, 4, hidden_size), dtype=torch.bfloat16, device=device),
        wo_a_w=torch.zeros(
            (local_groups, rank_dim, group_width), dtype=torch.uint8, device=device
        ),
        wo_a_s=torch.full(
            (local_groups, 128 * (group_width // 32)),
            127,
            dtype=torch.uint8,
            device=device,
        ),
        wo_b_w=torch.zeros(
            (hidden_size, local_groups * rank_dim), dtype=torch.uint8, device=device
        ),
        wo_b_s=torch.full(
            (((hidden_size + 127) // 128) * 128 * (local_groups * rank_dim // 32),),
            127,
            dtype=torch.uint8,
            device=device,
        ),
        attn_fn=torch.zeros((24, 4 * hidden_size), dtype=torch.float32, device=device),
        attn_scale=torch.ones((3,), dtype=torch.float32, device=device),
        attn_bias=torch.zeros((24,), dtype=torch.float32, device=device),
        ffn_norm_w=torch.ones((hidden_size,), dtype=torch.bfloat16, device=device),
        router_w=torch.zeros(
            (experts, hidden_size), dtype=torch.bfloat16, device=device
        ),
        gate_up_suh=torch.ones((hidden_size,), dtype=torch.float16, device=device),
        scratch=scratch,
        positions=torch.zeros((m,), dtype=torch.int64, device=device),
        cos_sin=torch.zeros((16, 64), dtype=torch.float32, device=device),
        correction_bias=torch.zeros((experts,), dtype=torch.float32, device=device),
    )
    good_pa = torch.zeros((full_rows, hidden_size), dtype=torch.uint8, device=device)
    short_sf = torch.zeros((m, hidden_size // 32), dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="p8_scale_flat"):
        pre(p8_packed_a=good_pa, p8_scale_flat=short_sf, **common)
    short_pa = torch.zeros((m, hidden_size), dtype=torch.uint8, device=device)
    good_sf = torch.zeros(
        (full_rows, hidden_size // 32), dtype=torch.uint8, device=device
    )
    with pytest.raises(ValueError, match="p8_packed_a"):
        pre(p8_packed_a=short_pa, p8_scale_flat=good_sf, **common)


def test_trellismx_wide_hidden_8704_tail_rmsnorm():
    """Verify TrellisMX PreFfn + PostFfn RMSNorm accumulates tiles >= 32 (H=8704 -> 34 tiles, tail-only)."""
    _require_sm120()
    device = torch.device("cuda:0")
    hidden_size = 8704  # 17 x 512 = 34 x 256-col tiles (> 32 warp lanes!)
    m, max_tokens = 4, 8
    experts, top_k = 32, 4
    local_groups, rank_dim, group_width = 1, 128, 512

    gen = torch.Generator(device=device).manual_seed(8704)
    resid_in = torch.zeros((m, 4, hidden_size), dtype=torch.bfloat16, device=device)
    resid_in[:, :, 8192:] = (
        torch.randn((m, 4, 512), generator=gen, device=device) * 1.5
    ).to(torch.bfloat16)
    attn_out = torch.zeros(
        (m, local_groups * group_width), dtype=torch.bfloat16, device=device
    )
    positions = torch.randint(
        0, 16, (m,), generator=gen, device=device, dtype=torch.int64
    )
    cos_sin = (
        torch.randn((32, 64), generator=gen, device=device, dtype=torch.float32) * 0.5
    )
    wo_a_w, wo_a_s, _ = _quantize_mxfp8_linear_weight(
        torch.randn((rank_dim, group_width), generator=gen, device=device) * 0.02
    )
    wo_a_w = wo_a_w.unsqueeze(0).contiguous()
    wo_a_s = wo_a_s.unsqueeze(0).contiguous()
    wo_b_w, wo_b_s, _ = _quantize_mxfp8_linear_weight(
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=gen, device=device
        )
        * 0.02
    )
    attn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.02
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    ffn_fn = torch.randn((24, 4 * hidden_size), generator=gen, device=device) * 0.02
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = torch.randn((24,), generator=gen, device=device) * 0.1
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=gen, device=device) * 0.05
    ).to(torch.bfloat16)
    correction_bias = torch.randn((experts,), generator=gen, device=device) * 0.05
    gu_suh, dn_svh = _make_random_p8_signs(
        hidden_size=hidden_size, device=device, seed=8705
    )

    pre = compile_trellismx_decode_pre_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
    )
    post = compile_trellismx_decode_post_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        emit_next_mxfp8=False,
    )
    scratch = torch.empty((pre.layout.total_bytes,), dtype=torch.uint8, device=device)
    init_trellismx_decode_scratch(scratch, pre.layout)
    p8_packed_a = torch.zeros((m, hidden_size), dtype=torch.uint8, device=device)
    p8_scale_flat = torch.zeros(
        (m, hidden_size // 32), dtype=torch.uint8, device=device
    )
    pre(
        attn_out=attn_out,
        resid_in=resid_in,
        wo_a_w=wo_a_w,
        wo_a_s=wo_a_s,
        wo_b_w=wo_b_w,
        wo_b_s=wo_b_s,
        attn_fn=attn_fn,
        attn_scale=attn_scale,
        attn_bias=attn_bias,
        ffn_norm_w=ffn_norm_w,
        router_w=router_w,
        gate_up_suh=gu_suh,
        p8_packed_a=p8_packed_a,
        p8_scale_flat=p8_scale_flat,
        scratch=scratch,
        positions=positions,
        cos_sin=cos_sin,
        correction_bias=correction_bias,
    )
    route_out = torch.zeros((m, top_k, hidden_size), dtype=torch.float32, device=device)
    resid_out = torch.empty_like(resid_in)
    next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
    post(
        route_output=route_out,
        down_svh=dn_svh,
        resid_out=resid_out,
        scratch=scratch,
        rows=m,
        ffn_fn=ffn_fn,
        ffn_scale=ffn_scale,
        ffn_bias=ffn_bias,
        next_norm_w=next_norm_w,
        next_y_norm=next_y_norm,
        next_pre_mix=next_pre_mix,
    )
    torch.cuda.synchronize(device)

    attn_pre, attn_post, attn_comb = mhc_fn_sinkhorn_reference(
        resid_in, attn_fn, attn_scale, attn_bias
    )
    pre_ref = mhc_post_contract_norm_reference(
        torch.zeros((m, hidden_size), dtype=torch.bfloat16, device=device),
        resid_in,
        attn_post,
        attn_comb,
        attn_pre,
        ffn_norm_w,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    got_y_ffn = (
        scratch.narrow(0, pre.layout.y_ffn_norm_off, m * hidden_size * 2)
        .view(torch.bfloat16)
        .view(m, hidden_size)
    )
    assert got_y_ffn[:, 8192:].float().norm().item() > 1.0
    _assert_close_cos(
        got_y_ffn,
        pre_ref["y_norm"],
        label="TrellisMX H=8704 tail-only y_ffn_norm",
        min_cos=0.9999,
        max_rel_l2=0.01,
    )
    resid_mid = pre_ref["resid_out"]
    ffn_pre, ffn_post, ffn_comb = mhc_fn_sinkhorn_reference(
        resid_mid, ffn_fn, ffn_scale, ffn_bias
    )
    post_ref = mhc_post_contract_norm_reference(
        torch.zeros((m, hidden_size), dtype=torch.bfloat16, device=device),
        resid_mid,
        ffn_post,
        ffn_comb,
        ffn_pre,
        next_norm_w,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )
    _assert_close_cos(
        next_y_norm,
        post_ref["y_norm"],
        label="TrellisMX H=8704 tail-only next_y_norm",
        min_cos=0.9999,
        max_rel_l2=0.01,
    )
