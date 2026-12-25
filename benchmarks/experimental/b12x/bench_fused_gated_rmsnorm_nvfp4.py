"""Cold-L2 SM120 CUDA-Graph A/B benchmark for FusedGatedRmsNormNvfp4Kernel.

The fused kernel uses FP32 per-head RMSNorm with FP64 overflow/underflow
recovery by default. Pass --fp64-norm for FP64 normalization on every head.
It combines RMSNorm, SiLU/Sigmoid gating and block-16 NVFP4 E2M1/UE4M3 128x4
swizzled quantization with configurable SM120 PDL (fast_math=False by default).
The unfused baseline uses two kernels:
  1. Fused gated-RMSNorm kernel producing BF16 into ``out_pad[:m]``:
     - For D=128 ``norm_before_gate=True`` (GDN/KDA shapes): b12x's in-repo
       Triton ``b12x.sequence.gdn_decode._kernels._gated_rmsnorm_kernel`` (1 launch).
       Qwen ratios compare against this Triton baseline, not the CuTe norm
       selected by standard GDN decode.
     - For D=512 ``norm_before_gate=False`` (Nemotron Mamba-2): a 1-launch
       Triton fused gate-before-RMSNorm kernel.
  2. ``b12x.quantization.nvfp4._impl.Bf16ToFp4TmaKernel``
     (``liveness_strategy="packed"``) on ``rows_pad = align_up(m, 128)`` rows.

For every ``M``, the benchmark compiles a single capacity bundle
(``max_m=align_up(max(ms), 128)``) and times three cold-L2 CUDA graphs:
  - ``2k_tma_us``: 2-kernel unfused baseline (norm on ``M`` rows + TMA on ``rows_pad`` rows).
  - ``fused_pad``: fused normalization and quantization on ``rows_pad`` rows.
    ``vs_2k_pad`` is ``2k_tma_us / fused_pad``. When ``M < rows_pad``, only
    the quantizers process equal row counts: the baseline normalizes ``M``
    rows while the padded fused kernel normalizes ``rows_pad``.
  - ``fused_m``: FusedGatedRmsNormNvfp4Kernel on ``M`` rows
    (total speedup = norm+quant fusion + removing 128-row TMA padding: ``vs_2k_m``).
"""

from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.math import align_up
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.quantization.nvfp4._fused_gated_rmsnorm_nvfp4 import (
    compile_fused_gated_rmsnorm_nvfp4,
    fused_gated_rmsnorm_nvfp4_scale_shape,
    fused_gated_rmsnorm_nvfp4_supported,
    launch_fused_gated_rmsnorm_nvfp4,
)
from b12x.quantization.nvfp4._impl import (
    allocate_bf16_to_fp4_tma_outputs,
    compile_bf16_to_fp4_tma,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    num_heads: int
    head_dim: int
    gate_activation: str
    norm_before_gate: bool


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("qwen38-gdn-h32-d128", 32, 128, "silu", True),
    BenchShape("qwen4-gdn-h48-d128", 48, 128, "silu", True),
    BenchShape("kimi3-kda-h64-d128", 64, 128, "sigmoid", True),
    BenchShape("nemotron-mamba-g8-d512", 8, 512, "silu", False),
)

_FP4_E2M1_LUT = (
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
)


def _dequant_swizzled_nvfp4(
    fp4_packed: torch.Tensor, scale_flat: torch.Tensor, *, m: int, total_k: int
) -> torch.Tensor:
    device = fp4_packed.device
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=device)
    lo = (fp4_packed & 0x0F).to(torch.long)
    hi = ((fp4_packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(m, total_k // 16, 16)
    num_k_groups = total_k // 64
    rows_pad = align_up(m, 128)
    sf_bytes = scale_flat.view(torch.uint8).reshape(
        rows_pad // 128, num_k_groups, 32, 4, 4
    )
    sf_lin = sf_bytes.permute(0, 3, 2, 1, 4).reshape(rows_pad, total_k // 16)[:m]
    scales = sf_lin.contiguous().view(torch.float8_e4m3fn).float()
    return (vals * scales.unsqueeze(-1)).reshape(m, total_k)


def _build_triton_gate_before_rmsnorm():
    """Return a 1-launch Triton fused gate-before-RMSNorm kernel for D=512."""
    import triton
    import triton.language as tl

    @triton.jit
    def _gate_before_rmsnorm_kernel(
        hidden_ptr,
        gate_ptr,
        weight_ptr,
        out_ptr,
        eps,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SIGMOID_GATE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, HEAD_DIM)
        row_off = pid.to(tl.int64) * HEAD_DIM + cols.to(tl.int64)
        h = tl.load(hidden_ptr + row_off).to(tl.float32)
        g = tl.load(gate_ptr + row_off).to(tl.float32)
        gate = tl.sigmoid(g)
        if not SIGMOID_GATE:
            gate = gate * g
        gated = h * gate
        var = tl.sum(gated * gated, axis=0) / HEAD_DIM
        normed = gated * tl.rsqrt(var + eps)
        w = tl.load(weight_ptr + cols).to(tl.float32)
        tl.store(out_ptr + row_off, (normed * w).to(tl.bfloat16))

    return _gate_before_rmsnorm_kernel


def _make_2k_norm_launcher(
    shape: BenchShape,
    *,
    m: int,
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    out_m: torch.Tensor,
    num_tokens_t: torch.Tensor,
    eps: float,
    gate_before_kernel,
):
    """Build a 1-launch fused gated-RMSNorm baseline launcher for ``shape``."""
    nh, hd = shape.num_heads, shape.head_dim
    is_sigmoid = shape.gate_activation == "sigmoid"

    if shape.norm_before_gate and hd == 128:
        from b12x.sequence.gdn_decode._kernels import _gated_rmsnorm_kernel

        stride_tok = nh * hd
        stride_hd = hd
        grid = (m * nh,)

        def _launch_b12x_gdn_norm() -> None:
            _gated_rmsnorm_kernel[grid](
                out_m,
                gate,
                weight,
                num_tokens_t,
                eps,
                m,
                stride_tok,
                stride_hd,
                stride_tok,
                stride_hd,
                VALUE_HEADS=nh,
                VALUE_HEAD_DIM=hd,
                SIGMOID_GATE=is_sigmoid,
                NORM_WEIGHT_FP32=False,
                KDA_NORM_FP32=True,
                num_warps=4,
            )

        return "b12x-gdn-triton", True, _launch_b12x_gdn_norm

    grid = (m * nh,)

    def _launch_triton_gate_before() -> None:
        gate_before_kernel[grid](
            hidden,
            gate,
            weight,
            out_m,
            eps,
            NUM_HEADS=nh,
            HEAD_DIM=hd,
            SIGMOID_GATE=is_sigmoid,
            num_warps=4,
        )

    return "triton-1launch", False, _launch_triton_gate_before


def _time_interleaved_cold_l2(
    graphs: list[torch.cuda.CUDAGraph],
    prepares: list[object],
    l2_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
) -> list[float]:
    n = len(graphs)
    starts = [
        [torch.cuda.Event(enable_timing=True) for _ in range(iters)] for _ in range(n)
    ]
    ends = [
        [torch.cuda.Event(enable_timing=True) for _ in range(iters)] for _ in range(n)
    ]

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            for idx in range(n):
                if prepares[idx] is not None:
                    prepares[idx]()
                l2_buf.zero_()
                graphs[idx].replay()
    stream.synchronize()

    with torch.cuda.stream(stream):
        for it in range(iters):
            order = [(it + offset) % n for offset in range(n)]
            for idx in order:
                if prepares[idx] is not None:
                    prepares[idx]()
                l2_buf.zero_()
                starts[idx][it].record(stream)
                graphs[idx].replay()
                ends[idx][it].record(stream)
    stream.synchronize()

    return [
        float(
            statistics.median(
                [
                    starts[idx][it].elapsed_time(ends[idx][it]) * 1000.0
                    for it in range(iters)
                ]
            )
        )
        for idx in range(n)
    ]


def run_benchmark(
    *,
    shapes: tuple[BenchShape, ...],
    ms: tuple[int, ...],
    warmup: int,
    iters: int,
    l2_flush_mib: int,
    fast_math: bool,
    dry_run: bool,
    use_pdl: bool | None = None,
    fp64_norm: bool = False,
) -> None:
    if dry_run:
        print(f"DRY-RUN contract check (CPU): fp64_norm={fp64_norm}")
        for shape in shapes:
            nh, hd = shape.num_heads, shape.head_dim
            k = nh * hd
            for m in ms:
                ok = fused_gated_rmsnorm_nvfp4_supported(
                    m=m,
                    num_heads=nh,
                    head_dim=hd,
                    gate_activation=shape.gate_activation,
                    scale_layout="swizzled_128x4",
                )
                sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(
                    m, nh, hd, scale_layout="swizzled_128x4"
                )
                assert ok, f"unsupported {shape} M={m}"
                print(
                    f"  {shape.name:24s} M={m:4d} x=({m},{nh},{hd}) "
                    f"fp4=({m},{k // 2}) sf={sf_shape} [OK]"
                )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (or pass --dry-run)")

    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    if major != 12:
        raise RuntimeError(
            f"bench_fused_gated_rmsnorm_nvfp4 requires Blackwell SM12x (major=12), "
            f"got sm_{major}{minor}"
        )

    if use_pdl is None:
        use_pdl = sm120_consumer_pdl_enabled(device, default=True)
    props = torch.cuda.get_device_properties(device)
    l2_mib = getattr(props, "L2_cache_size", 0) // (1024 * 1024)
    eff_flush_mib = max(l2_flush_mib, 2 * max(l2_mib, 128))
    l2_buf = torch.empty(
        (eff_flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device
    )
    l2_buf.zero_()
    stream = torch.cuda.Stream(device=device)
    gate_before_kernel = _build_triton_gate_before_rmsnorm()

    print(
        f"Device: {props.name} (sm_{major}{minor}, L2={l2_mib} MiB) | "
        f"L2 flush: {eff_flush_mib} MiB | warmup={warmup}, iters={iters}, "
        f"fp64_norm={fp64_norm}, fast_math={fast_math}, use_pdl={use_pdl}"
    )
    print(
        "vs_2k_pad = 2k_tma_us / fused_pad (norm rows: M vs tma_M; both quantize tma_M). "
        "Qwen baseline: Triton, not standard GDN decode's CuTe norm."
    )
    print(
        f"{'shape':24s} {'M':>4s} {'tma_M':>5s} {'norm_base':>15s} "
        f"{'2k_tma_us':>10s} {'fused_pad':>10s} {'fused_m':>10s} "
        f"{'vs_2k_pad':>9s} {'vs_2k_m':>8s} {'cos':>9s}"
    )

    eps = 1e-6
    max_bench_m = align_up(max(ms), 128)
    for shape in shapes:
        nh, hd = shape.num_heads, shape.head_dim
        k = nh * hd
        num_k_groups = k // 64
        # Compile ONE capacity bundle per shape and reuse across all M (dynamic grid_x).
        bundle = compile_fused_gated_rmsnorm_nvfp4(
            max_m=max_bench_m,
            num_heads=nh,
            head_dim=hd,
            gate_activation=shape.gate_activation,
            norm_before_gate=shape.norm_before_gate,
            fp64_norm=fp64_norm,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=device.index,
        )

        for m in ms:
            rows_pad = align_up(m, 128)
            with torch.cuda.stream(stream):
                g = torch.Generator(device=device).manual_seed(1337 + m + k)
                hidden_pad = (
                    torch.randn(
                        (rows_pad, nh, hd),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=g,
                    )
                    * 0.5
                )
                gate_pad = (
                    torch.randn(
                        (rows_pad, nh, hd),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=g,
                    )
                    * 0.5
                )
                hidden = hidden_pad[:m]
                gate = gate_pad[:m]
                weight = (
                    torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=g)
                    * 0.25
                    + 1.0
                )
                gs = torch.tensor([1.0], dtype=torch.float32, device=device)
                num_tokens_t = torch.tensor([m], dtype=torch.int32, device=device)

                # 2-kernel unfused baseline buffers (zero allocations inside capture).
                out_pad = torch.zeros(
                    (rows_pad, k), dtype=torch.bfloat16, device=device
                )
                out_m = out_pad[:m].view(m, nh, hd)
                tma_outs = allocate_bf16_to_fp4_tma_outputs(rows_pad, k, device=device)
                tma_runner = compile_bf16_to_fp4_tma(
                    rows_pad, k, liveness_strategy="packed"
                )
                norm_label, is_inplace_norm, launch_norm_2k = _make_2k_norm_launcher(
                    shape,
                    m=m,
                    hidden=hidden,
                    gate=gate,
                    weight=weight,
                    out_m=out_m,
                    num_tokens_t=num_tokens_t,
                    eps=eps,
                    gate_before_kernel=gate_before_kernel,
                )

                # Fused candidate buffers at M and at rows_pad.
                fp4_fused = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
                sf_fused = torch.empty(
                    fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd),
                    dtype=torch.uint8,
                    device=device,
                )
                fp4_fused_pad = torch.empty(
                    (rows_pad, k // 2), dtype=torch.uint8, device=device
                )
                sf_fused_pad = torch.empty(
                    fused_gated_rmsnorm_nvfp4_scale_shape(rows_pad, nh, hd),
                    dtype=torch.uint8,
                    device=device,
                )

                # Warmup all kernels outside CUDA-graph capture.
                if is_inplace_norm:
                    out_m.copy_(hidden)
                launch_norm_2k()
                tma_runner(out_pad, gs, tma_outs.packed_a_flat, tma_outs.scale_flat)
                launch_fused_gated_rmsnorm_nvfp4(
                    hidden,
                    gate,
                    weight,
                    fp4_fused,
                    sf_fused,
                    global_scale=gs,
                    eps=eps,
                    gate_activation=shape.gate_activation,
                    norm_before_gate=shape.norm_before_gate,
                    fp64_norm=fp64_norm,
                    fast_math=fast_math,
                    compiled=bundle,
                )
                if m < rows_pad:
                    launch_fused_gated_rmsnorm_nvfp4(
                        hidden_pad,
                        gate_pad,
                        weight,
                        fp4_fused_pad,
                        sf_fused_pad,
                        global_scale=gs,
                        eps=eps,
                        gate_activation=shape.gate_activation,
                        norm_before_gate=shape.norm_before_gate,
                        fp64_norm=fp64_norm,
                        fast_math=fast_math,
                        compiled=bundle,
                    )
            stream.synchronize()

            g_base = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_base, stream=stream):
                launch_norm_2k()
                tma_runner(out_pad, gs, tma_outs.packed_a_flat, tma_outs.scale_flat)

            g_fused_m = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fused_m, stream=stream):
                launch_fused_gated_rmsnorm_nvfp4(
                    hidden,
                    gate,
                    weight,
                    fp4_fused,
                    sf_fused,
                    global_scale=gs,
                    eps=eps,
                    gate_activation=shape.gate_activation,
                    norm_before_gate=shape.norm_before_gate,
                    fp64_norm=fp64_norm,
                    fast_math=fast_math,
                    compiled=bundle,
                )

            g_fused_pad = g_fused_m
            if m < rows_pad:
                g_fused_pad = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_fused_pad, stream=stream):
                    launch_fused_gated_rmsnorm_nvfp4(
                        hidden_pad,
                        gate_pad,
                        weight,
                        fp4_fused_pad,
                        sf_fused_pad,
                        global_scale=gs,
                        eps=eps,
                        gate_activation=shape.gate_activation,
                        norm_before_gate=shape.norm_before_gate,
                        fp64_norm=fp64_norm,
                        fast_math=fast_math,
                        compiled=bundle,
                    )

            # Fail-closed end-to-end parity verification vs exact 2-kernel baseline.
            with torch.cuda.stream(stream):
                if is_inplace_norm:
                    out_m.copy_(hidden)
                sf_fused.fill_(0xA5)
                fp4_fused.zero_()
                g_base.replay()
                g_fused_m.replay()
            stream.synchronize()

            dq_base = _dequant_swizzled_nvfp4(
                tma_outs.packed_a_storage[0, :m, :],
                tma_outs.scale_storage,
                m=m,
                total_k=k,
            )
            dq_fused = _dequant_swizzled_nvfp4(fp4_fused, sf_fused, m=m, total_k=k)
            if not bool(torch.isfinite(dq_fused).all().item()):
                raise RuntimeError(f"{shape.name}(M={m}): non-finite fused output")
            cos = float(
                F.cosine_similarity(
                    dq_fused.reshape(1, -1), dq_base.reshape(1, -1)
                ).item()
            )
            if not math.isfinite(cos) or cos < 0.9995:
                raise RuntimeError(
                    f"{shape.name}(M={m}): dequantized NVFP4 cosine vs 2-kernel baseline {cos:.6f} < 0.9995"
                )
            fp4_match = float(
                (fp4_fused == tma_outs.packed_a_storage[0, :m, :]).float().mean().item()
            )
            if not math.isfinite(fp4_match) or fp4_match < 0.95:
                raise RuntimeError(
                    f"{shape.name}(M={m}): FP4 byte match vs 2-kernel baseline {fp4_match:.4f} < 0.95"
                )
            sf_fused_lin = (
                sf_fused.view(torch.uint8)
                .reshape(rows_pad // 128, num_k_groups, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(rows_pad, k // 16)
            )
            sf_base_lin = (
                tma_outs.scale_storage.view(torch.uint8)
                .reshape(rows_pad // 128, num_k_groups, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .reshape(rows_pad, k // 16)[:m]
            )
            sf_match = float((sf_fused_lin[:m] == sf_base_lin).float().mean().item())
            if not math.isfinite(sf_match) or sf_match < 0.95:
                raise RuntimeError(
                    f"{shape.name}(M={m}): scale byte match vs 2-kernel baseline {sf_match:.4f} < 0.95"
                )
            if m < rows_pad and int(sf_fused_lin[m:].sum().item()) != 0:
                raise RuntimeError(
                    f"{shape.name}(M={m}): non-zero padded scale rows [{m}, {rows_pad})"
                )

            def _prep_base() -> None:
                if is_inplace_norm:
                    out_m.copy_(hidden)

            if m < rows_pad:
                t_base, t_fused_pad, t_fused_m = _time_interleaved_cold_l2(
                    [g_base, g_fused_pad, g_fused_m],
                    [_prep_base, None, None],
                    l2_buf,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                )
            else:
                t_base, t_fused_m = _time_interleaved_cold_l2(
                    [g_base, g_fused_m],
                    [_prep_base, None],
                    l2_buf,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                )
                t_fused_pad = t_fused_m

            vs_2k_pad = t_base / t_fused_pad if t_fused_pad > 0 else 0.0
            vs_2k_m = t_base / t_fused_m if t_fused_m > 0 else 0.0
            print(
                f"{shape.name:24s} {m:4d} {rows_pad:5d} {norm_label:>15s} "
                f"{t_base:10.2f} {t_fused_pad:10.2f} {t_fused_m:10.2f} "
                f"{vs_2k_pad:8.3f}x {vs_2k_m:7.3f}x {cos:9.6f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU contract verification only"
    )
    parser.add_argument("--ms", type=str, default="1,4,16,128,512")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--l2-flush-mib", type=int, default=256)
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Opt into fast_math NVFP4 quantization (default False matches library default)",
    )
    parser.add_argument(
        "--fp64-norm",
        action="store_true",
        help="Use FP64 RMSNorm on every head instead of FP32 with FP64 recovery",
    )
    parser.add_argument(
        "--no-pdl",
        action="store_true",
        help="Disable fused PDL (default: honor B12X_SM120_CONSUMER_PDL)",
    )
    args = parser.parse_args()
    ms = tuple(int(x.strip()) for x in args.ms.split(",") if x.strip())
    run_benchmark(
        shapes=DEFAULT_SHAPES,
        ms=ms,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush_mib=args.l2_flush_mib,
        fp64_norm=args.fp64_norm,
        fast_math=args.fast_math,
        use_pdl=False if args.no_pdl else None,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
