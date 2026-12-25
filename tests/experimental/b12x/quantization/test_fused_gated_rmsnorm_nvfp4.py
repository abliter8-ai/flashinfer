"""CPU contract, offline SM120 compile, and SM120 GPU parity tests for FusedGatedRmsNormNvfp4Kernel."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.compile_plan import program_keys
from b12x._lib.intrinsics.math import align_up
from b12x._lib.program_cache import _cache_containers
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.quantization.nvfp4._fused_gated_rmsnorm_nvfp4 import (
    FUSED_GATED_RMSNORM_NVFP4_MAX_M,
    FusedGatedRmsNormNvfp4Kernel,
    _CACHE_LOCK,
    _KERNEL_CACHE,
    clear_fused_gated_rmsnorm_nvfp4_cache,
    compile_fused_gated_rmsnorm_nvfp4,
    fused_gated_rmsnorm_nvfp4_scale_shape,
    fused_gated_rmsnorm_nvfp4_supported,
    launch_fused_gated_rmsnorm_nvfp4,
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


def _has_sm120() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
    return major == 12


def _current_cuda_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _make_cuda_gen(device: torch.device, seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def _swizzle_scales_128x4(scale_lin: torch.Tensor) -> torch.Tensor:
    """Convert [M, K//16] uint8 linear scales into SM120 128x4 swizzled [rows_pad, K//16]."""
    m, k_blocks = scale_lin.shape
    rows_pad = align_up(m, 128)
    num_k_groups = k_blocks // 4
    padded = torch.zeros(
        (rows_pad, k_blocks), dtype=torch.uint8, device=scale_lin.device
    )
    padded[:m] = scale_lin
    return (
        padded.reshape(rows_pad // 128, 4, 32, num_k_groups, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rows_pad, k_blocks)
    )


def _unswizzle_scales_128x4(
    scale_swz: torch.Tensor, *, m: int, total_k: int
) -> torch.Tensor:
    """Convert [rows_pad, K//16] swizzled scales back to [rows_pad, K//16] linear."""
    k_blocks = total_k // 16
    num_k_groups = total_k // 64
    rows_pad = align_up(m, 128)
    return (
        scale_swz.view(torch.uint8)
        .reshape(rows_pad // 128, num_k_groups, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(rows_pad, k_blocks)
    )


def _dequant_nvfp4(
    fp4_packed: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    m: int,
    total_k: int,
    scale_layout: str,
    global_scale: torch.Tensor,
) -> torch.Tensor:
    device = fp4_packed.device
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float64, device=device)
    lo = (fp4_packed & 0x0F).to(torch.long)
    hi = ((fp4_packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(m, total_k // 16, 16)
    if scale_layout == "swizzled_128x4":
        sf_lin = _unswizzle_scales_128x4(scale_out, m=m, total_k=total_k)[:m]
    else:
        sf_lin = scale_out.view(torch.uint8).reshape(m, total_k // 16)
    scales = sf_lin.contiguous().view(torch.float8_e4m3fn).double()
    gs = global_scale.double().reshape(-1)
    gs_col = (gs.expand(m) if gs.numel() == 1 else gs).unsqueeze(-1)
    dq_scaled = (vals * scales.unsqueeze(-1)).reshape(m, total_k)
    return torch.where(
        gs_col > 0.0, dq_scaled / gs_col, torch.zeros_like(dq_scaled)
    ).float()


def _quantize_fp4_e2m1_ref(
    vals_bf16_f32: torch.Tensor,
    global_scale_per_row: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference block-16 NVFP4 quantization matching b12x quantize_block_fp4."""
    m, total_k = vals_bf16_f32.shape
    blocks = vals_bf16_f32.reshape(m, total_k // 16, 16)
    nonfinite = (~torch.isfinite(blocks)).any(dim=-1)
    safe_blocks = torch.where(torch.isfinite(blocks), blocks, torch.zeros_like(blocks))
    block_amax = safe_blocks.abs().amax(dim=-1)

    gs = global_scale_per_row.float().reshape(m, 1)
    gs_ok = torch.isfinite(gs) & (gs > 0.0)
    active = (~nonfinite) & gs_ok

    scale_f32 = (block_amax * gs / 6.0).clamp(max=448.0)
    scale_f32 = torch.where(active, scale_f32, torch.zeros_like(scale_f32))
    scale_fp8 = scale_f32.to(torch.float8_e4m3fn)
    scale_u8 = scale_fp8.view(torch.uint8)
    scale_val = scale_fp8.float()

    # Exact threshold comparison matching b12x quantize_block_fp4 (scale_val / gs).
    valid_blk = active & (scale_val > 0.0)
    step_unit = torch.where(
        valid_blk, scale_val / gs, torch.zeros_like(scale_val)
    ).unsqueeze(-1)
    abs_v = torch.where(
        valid_blk.unsqueeze(-1), safe_blocks.abs(), torch.zeros_like(safe_blocks)
    )

    code = torch.zeros_like(abs_v, dtype=torch.uint8)
    code = torch.where(abs_v > 0.25 * step_unit, torch.full_like(code, 1), code)
    code = torch.where(abs_v >= 0.75 * step_unit, torch.full_like(code, 2), code)
    code = torch.where(abs_v > 1.25 * step_unit, torch.full_like(code, 3), code)
    code = torch.where(abs_v >= 1.75 * step_unit, torch.full_like(code, 4), code)
    code = torch.where(abs_v > 2.50 * step_unit, torch.full_like(code, 5), code)
    code = torch.where(abs_v >= 3.50 * step_unit, torch.full_like(code, 6), code)
    code = torch.where(abs_v > 5.00 * step_unit, torch.full_like(code, 7), code)
    code = torch.where(valid_blk.unsqueeze(-1), code, torch.zeros_like(code))

    # Canonicalize -0.0 nibble to +0.0 (matching quantize_block_fp4).
    sign_bit = torch.where(
        safe_blocks < 0.0, torch.full_like(code, 8), torch.zeros_like(code)
    )
    sign_nonzero = torch.where(code != 0, sign_bit, torch.zeros_like(sign_bit))
    nibble = code | sign_nonzero
    nibble = nibble.reshape(m, total_k // 2, 2)
    packed = (nibble[..., 0] | (nibble[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scale_u8.contiguous()


def _ref_fused_gated_rmsnorm_nvfp4(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    gate_activation: str = "silu",
    norm_before_gate: bool = True,
    round_normalized: bool = False,
    bf16_weight: bool = False,
    weight_offset: float = 0.0,
    scale_layout: str = "swizzled_128x4",
    global_scale: torch.Tensor | None = None,
    dynamic_global_scale: bool = False,
    live_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IEEE 754 FP64 RMSNorm + gate + BF16 + NVFP4 reference oracle."""
    m = hidden.shape[0]
    total_k = num_heads * head_dim
    device = hidden.device

    eps_f32 = struct.unpack("f", struct.pack("f", float(eps)))[0]
    w_off_f32 = struct.unpack("f", struct.pack("f", float(weight_offset)))[0]

    h_f32 = hidden.reshape(m, num_heads, head_dim).float()
    g_f32 = gate.reshape(m, num_heads, head_dim).float()
    w_f32 = weight.float()
    if w_f32.ndim == 1:
        w_f32 = w_f32.view(1, 1, head_dim)
    else:
        w_f32 = w_f32.view(1, num_heads, head_dim)
    if w_off_f32 != 0.0:
        w_f32 = w_f32 + w_off_f32

    sig = 1.0 / (1.0 + torch.exp(-g_f32))
    g_act = g_f32 * sig if gate_activation == "silu" else sig

    pre = h_f32 if norm_before_gate else (h_f32 * g_act)
    sum_sq = (pre.double() * pre.double()).sum(dim=-1, keepdim=True)
    mean_sq = sum_sq / float(head_dim) + float(eps_f32)
    inv_rms = torch.where(
        mean_sq == 0.0,
        torch.zeros_like(mean_sq),
        1.0 / torch.sqrt(mean_sq),
    )
    normed = (pre.double() * inv_rms).float()

    if round_normalized:
        normed = normed.to(torch.bfloat16).float()
        if bf16_weight:
            weighted = (
                (normed * w_f32.to(torch.bfloat16).float()).to(torch.bfloat16).float()
            )
        else:
            weighted = w_f32 * normed
    else:
        weighted = w_f32 * normed

    y = (weighted * g_act) if norm_before_gate else weighted
    y_bf16 = y.to(torch.bfloat16).reshape(m, total_k)

    if live_rows is not None:
        live_cnt = int(live_rows.item())
        live_mask = torch.arange(m, device=device) < live_cnt
        y_bf16 = torch.where(live_mask[:, None], y_bf16, torch.zeros_like(y_bf16))
    else:
        live_mask = torch.ones((m,), dtype=torch.bool, device=device)

    y_q_f32 = y_bf16.float()

    if dynamic_global_scale:
        finite_row = torch.isfinite(y_q_f32).all(dim=-1)
        safe_y = torch.where(
            torch.isfinite(y_q_f32), y_q_f32, torch.zeros_like(y_q_f32)
        )
        row_amax = safe_y.abs().amax(dim=-1)
        valid_amax = live_mask & finite_row & (row_amax > 0.0)
        cand = torch.where(
            valid_amax,
            torch.tensor(448.0 * 6.0, dtype=torch.float32, device=device) / row_amax,
            torch.ones_like(row_amax),
        )
        gs_per_row = torch.where(
            valid_amax & torch.isfinite(cand) & (cand > 0.0),
            cand,
            torch.ones_like(row_amax),
        ).float()
    else:
        assert global_scale is not None
        gs_flat = global_scale.float().reshape(-1)
        gs_per_row = gs_flat.expand(m).contiguous() if gs_flat.numel() == 1 else gs_flat

    fp4_packed, scale_lin = _quantize_fp4_e2m1_ref(y_q_f32, gs_per_row)
    if live_rows is not None:
        fp4_packed = torch.where(
            live_mask[:, None], fp4_packed, torch.zeros_like(fp4_packed)
        )
        scale_lin = torch.where(
            live_mask[:, None], scale_lin, torch.zeros_like(scale_lin)
        )

    scale_out = (
        _swizzle_scales_128x4(scale_lin)
        if scale_layout == "swizzled_128x4"
        else scale_lin
    )
    return y_bf16, fp4_packed, scale_out, gs_per_row


# ---------------------------------------------------------------------------
# CPU Contract, AST, and Offline SM120 Compile Tests
# ---------------------------------------------------------------------------


def test_supported_and_scale_shape_contracts():
    assert fused_gated_rmsnorm_nvfp4_supported(m=1, num_heads=32, head_dim=128)
    assert fused_gated_rmsnorm_nvfp4_supported(
        m=512,
        num_heads=64,
        head_dim=128,
        gate_activation="sigmoid",
        dynamic_global_scale=True,
    )
    assert fused_gated_rmsnorm_nvfp4_supported(
        m=128, num_heads=8, head_dim=512, weight_dtype="float32", scale_layout="linear"
    )
    assert fused_gated_rmsnorm_nvfp4_supported(
        m=16, num_heads=64, head_dim=512, dynamic_global_scale=False
    )  # K = 32768 static OK

    assert not fused_gated_rmsnorm_nvfp4_supported(m=0, num_heads=32, head_dim=128)
    assert not fused_gated_rmsnorm_nvfp4_supported(m=True, num_heads=32, head_dim=128)
    assert not fused_gated_rmsnorm_nvfp4_supported(
        m=FUSED_GATED_RMSNORM_NVFP4_MAX_M + 1, num_heads=32, head_dim=128
    )
    assert not fused_gated_rmsnorm_nvfp4_supported(m=16, num_heads=32, head_dim=96)
    assert not fused_gated_rmsnorm_nvfp4_supported(m=16, num_heads=0, head_dim=128)
    assert not fused_gated_rmsnorm_nvfp4_supported(
        m=16, num_heads=65, head_dim=128, dynamic_global_scale=True
    )
    assert not fused_gated_rmsnorm_nvfp4_supported(
        m=16, num_heads=32, head_dim=128, gate_activation="gelu"
    )
    assert not fused_gated_rmsnorm_nvfp4_supported(
        m=16, num_heads=32, head_dim=128, weight_dtype="float16"
    )
    assert not fused_gated_rmsnorm_nvfp4_supported(
        m=16, num_heads=32, head_dim=128, bf16_weight=True, round_normalized=False
    )
    assert not fused_gated_rmsnorm_nvfp4_supported(
        m=16,
        num_heads=32,
        head_dim=128,
        dynamic_global_scale=True,
        per_row_global_scale=True,
    )

    assert fused_gated_rmsnorm_nvfp4_scale_shape(0, 32, 128) == (0, 256)
    assert fused_gated_rmsnorm_nvfp4_scale_shape(1, 32, 128) == (128, 256)
    assert fused_gated_rmsnorm_nvfp4_scale_shape(129, 32, 128) == (256, 256)
    assert fused_gated_rmsnorm_nvfp4_scale_shape(7, 8, 512, scale_layout="linear") == (
        7,
        256,
    )


def test_smem_and_kernel_geometry_contracts():
    k_static = FusedGatedRmsNormNvfp4Kernel(max_m=16, num_heads=64, head_dim=128)
    assert k_static.smem_bytes() == 0
    assert k_static.threads_per_head == 8
    assert k_static.heads_per_pass == 32
    assert k_static.num_passes == 2
    assert k_static.split_k_grid
    assert k_static.grid_y == k_static.num_passes
    assert k_static.grid_ctas == 128

    k_dyn_reg = FusedGatedRmsNormNvfp4Kernel(
        max_m=16, num_heads=32, head_dim=128, dynamic_global_scale=True
    )
    assert not k_dyn_reg.use_smem_row
    assert k_dyn_reg.smem_bytes() == 80

    k_dyn_smem = FusedGatedRmsNormNvfp4Kernel(
        max_m=5000, num_heads=64, head_dim=128, dynamic_global_scale=True
    )
    assert k_dyn_smem.use_smem_row
    assert k_dyn_smem.num_passes == 2
    assert not k_dyn_smem.split_k_grid
    assert k_dyn_smem.grid_y == 1
    assert k_dyn_smem.smem_bytes() == 80 + (8192 // 2) * 4
    assert k_dyn_smem.smem_bytes() <= 48 * 1024
    assert k_dyn_smem.grid_ctas == 4096

    for nh, passes in ((32, 1), (33, 2), (129, 5), (256, 8)):
        kernel = FusedGatedRmsNormNvfp4Kernel(max_m=1, num_heads=nh, head_dim=128)
        assert kernel.split_k_grid == (passes > 1)
        assert kernel.grid_y == passes


def test_launch_validation_aliasing_and_view_bits_cpu():
    h0 = torch.empty((0, 4, 128), dtype=torch.bfloat16)
    g0 = torch.empty((0, 4, 128), dtype=torch.bfloat16)
    w0 = torch.ones((128,), dtype=torch.bfloat16)
    fp4_0 = torch.empty((0, 256), dtype=torch.uint8)
    sf_0 = torch.empty((0, 32), dtype=torch.uint8)
    gs = torch.tensor([1.0], dtype=torch.float32)

    # m == 0 succeeds on CPU as a validated no-op (including exact in-place normed_out is hidden).
    launch_fused_gated_rmsnorm_nvfp4(
        h0, g0, w0, fp4_0, sf_0, global_scale=gs, normed_out=h0
    )

    h = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    g = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.bfloat16)
    fp4 = torch.zeros((4, 256), dtype=torch.uint8)
    sf = torch.zeros((128, 32), dtype=torch.uint8)

    with pytest.raises(ValueError, match="Exactly one of global_scale"):
        launch_fused_gated_rmsnorm_nvfp4(h, g, w, fp4, sf)
    with pytest.raises(ValueError, match="Exactly one of global_scale"):
        launch_fused_gated_rmsnorm_nvfp4(
            h, g, w, fp4, sf, global_scale=gs, global_scale_out=torch.zeros((4,))
        )
    # Negative eps (including tiny negative float that narrows to -0.0 in FP32).
    with pytest.raises(ValueError, match="eps must be >= 0"):
        launch_fused_gated_rmsnorm_nvfp4(h, g, w, fp4, sf, global_scale=gs, eps=-1e-6)
    with pytest.raises(ValueError, match="eps must be >= 0"):
        launch_fused_gated_rmsnorm_nvfp4(h, g, w, fp4, sf, global_scale=gs, eps=-1e-100)
    # Non-int max_m rejected even on m == 0 fast path.
    with pytest.raises(TypeError, match="max_m must be an int"):
        launch_fused_gated_rmsnorm_nvfp4(
            h0,
            g0,
            w0,
            fp4_0,
            sf_0,
            global_scale=gs,
            max_m=1.5,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="max_m must be an int"):
        launch_fused_gated_rmsnorm_nvfp4(
            h0,
            g0,
            w0,
            fp4_0,
            sf_0,
            global_scale=gs,
            max_m=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="neg or conj"):
        launch_fused_gated_rmsnorm_nvfp4(
            torch._neg_view(h), g, w, fp4, sf, global_scale=gs
        )

    # Bad gate row stride (not 16B aligned) rejected for M > 1, allowed for M == 1.
    big_g = torch.zeros((4, 516), dtype=torch.bfloat16)
    bad_g = big_g[:, :512]
    with pytest.raises(ValueError, match="divisible by 8"):
        launch_fused_gated_rmsnorm_nvfp4(h, bad_g, w, fp4, sf, global_scale=gs)

    h1 = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    g1_strided = torch.zeros((1, 513), dtype=torch.bfloat16)[:, :512]
    fp4_1 = torch.zeros((1, 256), dtype=torch.uint8)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_nvfp4(h1, g1_strided, w, fp4_1, sf, global_scale=gs)

    # Aliasing between fp4_out and hidden rejected.
    raw = torch.zeros((4, 1024), dtype=torch.uint8)
    h_raw = raw.view(torch.bfloat16).reshape(4, 4, 128)
    fp4_ov = raw[:1].reshape(4, 256)
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_gated_rmsnorm_nvfp4(h_raw, g, w, fp4_ov, sf, global_scale=gs)

    # Partial overlap between normed_out and hidden rejected; exact in-place reaches CUDA check.
    big_h = torch.zeros((8, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_gated_rmsnorm_nvfp4(
            big_h[:4], g, w, fp4, sf, global_scale=gs, normed_out=big_h[2:6]
        )
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_gated_rmsnorm_nvfp4(
            h, g, w, fp4, sf, global_scale=gs, normed_out=h
        )


def test_pdl_ast_cache_immutability_and_frozen_guard_contracts():
    src_path = Path(inspect.getsourcefile(FusedGatedRmsNormNvfp4Kernel))
    tree = ast.parse(src_path.read_text())

    kernel_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "FusedGatedRmsNormNvfp4Kernel"
    )
    kernel_fn = next(
        n
        for n in kernel_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    calls = sorted(
        (
            (
                node.lineno,
                node.col_offset,
                node.func.id if isinstance(node.func, ast.Name) else node.func.attr,
            )
            for node in ast.walk(kernel_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Name, ast.Attribute))
        ),
        key=lambda x: (x[0], x[1]),
    )
    wait_lines = [ln for ln, _, nm in calls if nm == "griddepcontrol_wait"]
    launch_lines = [
        ln for ln, _, nm in calls if nm == "griddepcontrol_launch_dependents"
    ]
    assert len(wait_lines) == 1
    assert len(launch_lines) == 1
    pdl_wait_ln = wait_lines[0]
    pdl_launch_ln = launch_lines[0]
    global_ops = {
        "ld_global_u32",
        "ld_global_f32",
        "ld_global_v4_u32",
        "ld_global_v4_f32",
        "st_global_u32",
        "st_global_u64",
        "st_global_f32",
        "st_global_v4_u32",
    }
    for ln, _, name in calls:
        if name in global_ops:
            assert pdl_wait_ln < ln < pdl_launch_ln

    # Verify _KERNEL_CACHE is registered in global b12x program cache containers.
    assert any(
        (getattr(c, "cache", c[0] if isinstance(c, tuple) else c) is _KERNEL_CACHE)
        and (
            getattr(c, "lock", c[2] if isinstance(c, tuple) and len(c) > 2 else None)
            is _CACHE_LOCK
        )
        for c in _cache_containers()
    )

    # Verify bundle is frozen (immutable).
    from b12x.quantization.nvfp4._fused_gated_rmsnorm_nvfp4 import (
        _FusedGatedRmsNormNvfp4Bundle,
    )

    assert dataclasses.is_dataclass(_FusedGatedRmsNormNvfp4Bundle)
    dummy = _FusedGatedRmsNormNvfp4Bundle(
        _kernels=(object(),),
        max_m=16,
        num_heads=32,
        head_dim=128,
        gate_activation="silu",
        norm_before_gate=True,
        weight_per_head=False,
        weight_dtype="bfloat16",
        round_normalized=False,
        bf16_weight=False,
        has_weight_offset=False,
        scale_layout="swizzled_128x4",
        emit_normed=False,
        dynamic_global_scale=False,
        per_row_global_scale=False,
        has_live_rows=False,
        fast_math=False,
        use_pdl=True,
        device_ordinal=0,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        dummy.num_heads = 64  # type: ignore[misc]

    # Verify _is_unresolved_deferred_kernel inspects _resolved without triggering _load().
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey
    from b12x.quantization.nvfp4._fused_gated_rmsnorm_nvfp4 import (
        _is_unresolved_deferred_kernel,
    )

    deferred = DeferredCuTeKernel(ProgramKey("cute", "abc123", "test_deferred"), ("k",))
    assert _is_unresolved_deferred_kernel(deferred)
    object.__setattr__(deferred, "_resolved", object())
    assert not _is_unresolved_deferred_kernel(deferred)

    # Verify frozen kernel resolution raises KernelResolutionFrozenError on cold compile
    # regardless of GPU 0 capability.
    clear_fused_gated_rmsnorm_nvfp4_cache()
    test_ord = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    with kernel_resolution_guard("test_freeze"):
        with pytest.raises(KernelResolutionFrozenError):
            compile_fused_gated_rmsnorm_nvfp4(
                max_m=16,
                num_heads=32,
                head_dim=128,
                device_ordinal=test_ord,
            )


def test_offline_sm120_cute_compile_variants():
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8
    from b12x._lib.utils.pointers import make_ptr

    gmem = cute.AddressSpace.gmem
    p_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    p_f32_16 = make_ptr(Float32, 16, gmem, assumed_align=16)
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)

    for cfg in (
        dict(
            max_m=128,
            num_heads=32,
            head_dim=128,
            gate_activation="silu",
            norm_before_gate=True,
            emit_normed=True,
            has_live_rows=True,
            use_pdl=True,
        ),
        dict(
            max_m=6,
            num_heads=1,
            head_dim=64,
            gate_activation="sigmoid",
            emit_normed=True,
            dynamic_global_scale=True,
            use_pdl=False,
        ),
        dict(max_m=128, num_heads=33, head_dim=128, fp64_norm=True),
        dict(
            max_m=128,
            num_heads=64,
            head_dim=128,
            gate_activation="sigmoid",
            norm_before_gate=False,
            weight_per_head=True,
            weight_dtype="float32",
            dynamic_global_scale=True,
            fast_math=True,
            use_pdl=True,
        ),
    ):
        k = FusedGatedRmsNormNvfp4Kernel(**cfg)
        p_w = p_bf16 if k.weight_is_bf16 else p_f32_16
        compiled = cute.compile(
            k,
            p_bf16,
            p_bf16,
            p_w,
            p_f32,
            p_f32,
            p_i32,
            p_bf16,
            p_u8,
            p_u8,
            Int64(k.total_k),
            Float32(1e-6),
            Float32(0.0),
            Int32(k.max_m),
            Int32(align_up(k.max_m, 128)),
            Int32(k.grid_ctas),
            cuda.CUstream(0),
            options="--gpu-arch=sm_120a",
            no_jit_engine=True,
        )
        assert compiled is not None


# ---------------------------------------------------------------------------
# SM120 GPU Parity, Edge-Case, PDL, and CUDA-Graph Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    "num_heads,head_dim,gate_activation,norm_before_gate,weight_per_head,weight_dtype",
    [
        (32, 128, "silu", True, False, torch.bfloat16),  # Qwen3.8/Qwen4 GDN
        (48, 128, "silu", True, False, torch.float32),  # Qwen4 wide GDN
        (64, 128, "sigmoid", True, False, torch.bfloat16),  # Kimi-3 / GLM-5.3 KDA
        (8, 512, "silu", False, True, torch.float32),  # Nemotron-H Mamba-2
        (3, 256, "sigmoid", False, True, torch.bfloat16),  # Non-pow2 heads D=256
        (1, 64, "silu", True, False, torch.bfloat16),  # Minimal D=64
    ],
)
@pytest.mark.parametrize("m", [1, 7, 131])
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
@pytest.mark.parametrize("fast_math", [False, True])
def test_gpu_parity_flagship_shapes_and_modes(
    num_heads: int,
    head_dim: int,
    gate_activation: str,
    norm_before_gate: bool,
    weight_per_head: bool,
    weight_dtype: torch.dtype,
    m: int,
    scale_layout: str,
    fast_math: bool,
):
    device = _current_cuda_device()
    gen = _make_cuda_gen(device, 1000 + m * 31 + num_heads * 7 + head_dim)
    total_k = num_heads * head_dim

    hidden = torch.randn(
        (m, num_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate = torch.randn(
        (m, num_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen
    )
    w_shape = (num_heads, head_dim) if weight_per_head else (head_dim,)
    weight = (
        torch.randn(w_shape, dtype=torch.float32, device=device, generator=gen) * 0.5
        + 1.0
    ).to(weight_dtype)

    ref_y_pre, _, _, _ = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=num_heads,
        head_dim=head_dim,
        gate_activation=gate_activation,
        norm_before_gate=norm_before_gate,
        scale_layout=scale_layout,
        dynamic_global_scale=True,
    )
    amax = float(ref_y_pre.float().abs().max().item())
    gs = torch.tensor(
        [(448.0 * 6.0) / max(amax, 1e-3)], dtype=torch.float32, device=device
    )

    ref_normed, ref_fp4, ref_sf, _ = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=num_heads,
        head_dim=head_dim,
        gate_activation=gate_activation,
        norm_before_gate=norm_before_gate,
        scale_layout=scale_layout,
        global_scale=gs,
    )

    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(
        m, num_heads, head_dim, scale_layout=scale_layout
    )
    normed_out = torch.full((m, total_k), -99.0, dtype=torch.bfloat16, device=device)
    fp4_out = torch.full((m, total_k // 2), 0xA5, dtype=torch.uint8, device=device)
    scale_out = torch.full(sf_shape, 0xA5, dtype=torch.uint8, device=device)

    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale=gs,
        normed_out=normed_out,
        gate_activation=gate_activation,
        norm_before_gate=norm_before_gate,
        scale_layout=scale_layout,
        fast_math=fast_math,
        use_pdl=True,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        normed_out.float(), ref_normed.float(), rtol=2e-2, atol=2e-2
    )

    dq_got = _dequant_nvfp4(
        fp4_out,
        scale_out,
        m=m,
        total_k=total_k,
        scale_layout=scale_layout,
        global_scale=gs,
    )
    dq_ref = _dequant_nvfp4(
        ref_fp4,
        ref_sf,
        m=m,
        total_k=total_k,
        scale_layout=scale_layout,
        global_scale=gs,
    )
    cos = float(
        F.cosine_similarity(dq_got.reshape(1, -1), dq_ref.reshape(1, -1)).item()
    )
    assert cos >= 0.9998, f"low cosine {cos}"
    rel_l2 = float(((dq_got - dq_ref).norm() / dq_ref.norm().clamp(min=1e-6)).item())
    assert rel_l2 <= 0.03, f"high rel_l2={rel_l2:.5f}"

    if not fast_math:
        fp4_exact = float((fp4_out == ref_fp4).float().mean().item())
        assert fp4_exact >= 0.995, f"fp4_exact={fp4_exact:.4f}"

    if scale_layout == "swizzled_128x4":
        sf_got_lin = _unswizzle_scales_128x4(scale_out, m=m, total_k=total_k)
        sf_ref_lin = _unswizzle_scales_128x4(ref_sf, m=m, total_k=total_k)
        sf_match = float((sf_got_lin[:m] == sf_ref_lin[:m]).float().mean().item())
        assert sf_match >= 0.995, f"sf_match={sf_match:.4f}"
        rows_pad = align_up(m, 128)
        if m < rows_pad:
            assert int(sf_got_lin[m:].sum().item()) == 0
    else:
        sf_match = float((scale_out == ref_sf).float().mean().item())
        assert sf_match >= 0.995, f"sf_match={sf_match:.4f}"


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("dynamic_gs", [False, True])
def test_gpu_strided_gate_and_inplace_normed_out(dynamic_gs: bool):
    device = _current_cuda_device()
    m, nh, hd = 19, 32, 128
    k = nh * hd
    gen = _make_cuda_gen(device, 2026 + int(dynamic_gs))

    hidden = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    fused_qkvz = torch.randn(
        (m, 3 * k), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate_strided = fused_qkvz[:, k : 2 * k].view(m, nh, hd)
    weight = (
        torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        + 1.0
    )

    gs = torch.tensor([12.5], dtype=torch.float32, device=device)
    ref_normed, ref_fp4, ref_sf, ref_gs = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate_strided.contiguous(),
        weight,
        num_heads=nh,
        head_dim=hd,
        global_scale=None if dynamic_gs else gs,
        dynamic_global_scale=dynamic_gs,
    )

    hidden_inplace = hidden.clone()
    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    scale_out = torch.full(sf_shape, 0xFF, dtype=torch.uint8, device=device)
    gs_out = (
        torch.empty((m,), dtype=torch.float32, device=device) if dynamic_gs else None
    )

    launch_fused_gated_rmsnorm_nvfp4(
        hidden_inplace,
        gate_strided,
        weight,
        fp4_out,
        scale_out,
        global_scale=None if dynamic_gs else gs,
        global_scale_out=gs_out,
        normed_out=hidden_inplace,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        hidden_inplace.reshape(m, k).float(), ref_normed.float(), rtol=2e-2, atol=2e-2
    )
    if dynamic_gs:
        assert gs_out is not None
        torch.testing.assert_close(gs_out, ref_gs, rtol=1e-4, atol=1e-4)
    assert float((fp4_out == ref_fp4).float().mean().item()) >= 0.995
    sf_lin = _unswizzle_scales_128x4(scale_out, m=m, total_k=k)
    ref_sf_lin = _unswizzle_scales_128x4(ref_sf, m=m, total_k=k)
    assert float((sf_lin[:m] == ref_sf_lin[:m]).float().mean().item()) >= 0.995
    assert int(sf_lin[m:].sum().item()) == 0


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    "round_normalized,bf16_weight,weight_offset",
    [
        (False, False, 0.0),
        (True, False, 0.0),
        (True, True, 0.0),
        (True, True, 1.0),
        (False, False, 1.0),
    ],
)
def test_gpu_round_normalized_bf16_weight_and_weight_offset(
    round_normalized: bool,
    bf16_weight: bool,
    weight_offset: float,
):
    device = _current_cuda_device()
    m, nh, hd = 11, 16, 128
    k = nh * hd
    gen = _make_cuda_gen(device, 3030)

    hidden = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
    gate = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
    weight = torch.randn((hd,), dtype=torch.float32, device=device, generator=gen) * 0.3
    gs = torch.tensor([8.0], dtype=torch.float32, device=device)

    ref_normed, ref_fp4, ref_sf, _ = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=nh,
        head_dim=hd,
        round_normalized=round_normalized,
        bf16_weight=bf16_weight,
        weight_offset=weight_offset,
        global_scale=gs,
    )

    normed_out = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    scale_out = torch.empty(
        fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd),
        dtype=torch.uint8,
        device=device,
    )

    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale=gs,
        normed_out=normed_out,
        round_normalized=round_normalized,
        bf16_weight=bf16_weight,
        weight_offset=weight_offset,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        normed_out.float(), ref_normed.float(), rtol=2e-2, atol=2e-2
    )
    assert float((fp4_out == ref_fp4).float().mean().item()) >= 0.995
    sf_lin = _unswizzle_scales_128x4(scale_out, m=m, total_k=k)
    ref_sf_lin = _unswizzle_scales_128x4(ref_sf, m=m, total_k=k)
    assert float((sf_lin[:m] == ref_sf_lin[:m]).float().mean().item()) >= 0.995


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("num_heads,head_dim", [(32, 128), (64, 128)])
def test_gpu_dynamic_and_per_row_global_scale(num_heads: int, head_dim: int):
    device = _current_cuda_device()
    m = 23
    k = num_heads * head_dim
    gen = _make_cuda_gen(device, 4040 + num_heads)

    hidden = torch.randn(
        (m, num_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen
    )
    row_mult = torch.linspace(0.05, 12.0, m, device=device, dtype=torch.bfloat16).view(
        m, 1, 1
    )
    gate = (
        torch.randn(
            (m, num_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen
        )
        * row_mult
    )
    weight = (
        torch.randn((head_dim,), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.2
        + 1.0
    )

    _, ref_fp4, ref_sf, ref_gs = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=num_heads,
        head_dim=head_dim,
        dynamic_global_scale=True,
    )

    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(m, num_heads, head_dim)
    fp4_dyn = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_dyn = torch.full(sf_shape, 0xCC, dtype=torch.uint8, device=device)
    gs_out = torch.empty((m,), dtype=torch.float32, device=device)

    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_dyn,
        sf_dyn,
        global_scale_out=gs_out,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(gs_out, ref_gs, rtol=1e-4, atol=1e-4)
    dq_dyn = _dequant_nvfp4(
        fp4_dyn,
        sf_dyn,
        m=m,
        total_k=k,
        scale_layout="swizzled_128x4",
        global_scale=gs_out,
    )
    dq_ref = _dequant_nvfp4(
        ref_fp4,
        ref_sf,
        m=m,
        total_k=k,
        scale_layout="swizzled_128x4",
        global_scale=ref_gs,
    )
    cos = float(
        F.cosine_similarity(dq_dyn.reshape(1, -1), dq_ref.reshape(1, -1)).item()
    )
    assert cos >= 0.9998
    assert int(_unswizzle_scales_128x4(sf_dyn, m=m, total_k=k)[m:].sum().item()) == 0

    # Precompiled static per-row global_scale bundle must retain program keys AND
    # serve BOTH M=23 and M=1 (shape (1,) ambiguity) under kernel_resolution_guard.
    pr_bundle = compile_fused_gated_rmsnorm_nvfp4(
        max_m=m,
        num_heads=num_heads,
        head_dim=head_dim,
        per_row_global_scale=True,
        device_ordinal=device.index,
    )
    assert len(program_keys(pr_bundle)) >= 1

    fp4_pr = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_pr = torch.full(sf_shape, 0xBB, dtype=torch.uint8, device=device)
    fp4_m1 = torch.empty((1, k // 2), dtype=torch.uint8, device=device)
    sf_m1 = torch.full(
        fused_gated_rmsnorm_nvfp4_scale_shape(1, num_heads, head_dim),
        0xBB,
        dtype=torch.uint8,
        device=device,
    )
    with kernel_resolution_guard("per_row_reuse"):
        launch_fused_gated_rmsnorm_nvfp4(
            hidden,
            gate,
            weight,
            fp4_pr,
            sf_pr,
            global_scale=gs_out,
            compiled=pr_bundle,
        )
        launch_fused_gated_rmsnorm_nvfp4(
            hidden[:1].contiguous(),
            gate[:1].contiguous(),
            weight,
            fp4_m1,
            sf_m1,
            global_scale=gs_out[:1].contiguous(),
            compiled=pr_bundle,
        )
    torch.cuda.synchronize()
    assert torch.equal(fp4_pr, fp4_dyn)
    assert torch.equal(sf_pr, sf_dyn)
    assert torch.equal(fp4_m1[0], fp4_dyn[0])
    assert torch.equal(
        _unswizzle_scales_128x4(sf_m1, m=1, total_k=k)[0],
        _unswizzle_scales_128x4(sf_dyn, m=m, total_k=k)[0],
    )


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("live_val", [-1, 0, 5, 16])
def test_gpu_live_rows_masking(live_val: int):
    device = _current_cuda_device()
    m, nh, hd = 16, 16, 128
    k = nh * hd
    gen = _make_cuda_gen(device, 5050 + live_val)

    hidden = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    weight = torch.ones((hd,), dtype=torch.bfloat16, device=device)
    live_rows = torch.tensor([live_val], dtype=torch.int32, device=device)

    ref_normed, ref_fp4, ref_sf, ref_gs = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=nh,
        head_dim=hd,
        dynamic_global_scale=True,
        live_rows=live_rows,
    )

    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd)
    normed_out = torch.full((m, k), 7.0, dtype=torch.bfloat16, device=device)
    fp4_out = torch.full((m, k // 2), 0xFF, dtype=torch.uint8, device=device)
    scale_out = torch.full(sf_shape, 0xFF, dtype=torch.uint8, device=device)
    gs_out = torch.full((m,), -5.0, dtype=torch.float32, device=device)

    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale_out=gs_out,
        normed_out=normed_out,
        live_rows=live_rows,
    )
    torch.cuda.synchronize()

    eff_live = max(0, min(live_val, m))
    if eff_live < m:
        assert int((normed_out[eff_live:] != 0).sum().item()) == 0
        assert int(fp4_out[eff_live:].sum().item()) == 0
        assert torch.all(gs_out[eff_live:] == 1.0)
    sf_lin = _unswizzle_scales_128x4(scale_out, m=m, total_k=k)
    ref_sf_lin = _unswizzle_scales_128x4(ref_sf, m=m, total_k=k)
    assert int(sf_lin[eff_live:].sum().item()) == 0
    if eff_live > 0:
        torch.testing.assert_close(
            normed_out[:eff_live].float(),
            ref_normed[:eff_live].float(),
            rtol=2e-2,
            atol=2e-2,
        )
        torch.testing.assert_close(
            gs_out[:eff_live], ref_gs[:eff_live], rtol=1e-4, atol=1e-4
        )
        assert (
            float((fp4_out[:eff_live] == ref_fp4[:eff_live]).float().mean().item())
            >= 0.995
        )
        assert (
            float((sf_lin[:eff_live] == ref_sf_lin[:eff_live]).float().mean().item())
            >= 0.995
        )


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_grid_stride_smem_reuse_m4105():
    """Exercises grid_x=4096 grid-stride loop + SMEM reuse barrier on BOTH 0:9 and 4096:4105."""
    device = _current_cuda_device()
    m, nh, hd = (
        4105,
        64,
        128,
    )  # K=8192 -> use_smem_row=True, M > 4096 -> grid-stride reuse
    k = nh * hd
    gen = _make_cuda_gen(device, 6060)

    hidden = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    weight = (
        torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        + 1.0
    )

    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd)
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    scale_out = torch.full(sf_shape, 0x77, dtype=torch.uint8, device=device)
    gs_out = torch.empty((m,), dtype=torch.float32, device=device)

    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale_out=gs_out,
    )
    torch.cuda.synchronize()

    sf_lin = _unswizzle_scales_128x4(scale_out, m=m, total_k=k)
    # Verify BOTH first-iteration rows (0:9) and second-iteration rows (4096:4105) of CTAs 0..8.
    for row_slice in (slice(0, 9), slice(4096, m)):
        _, ref_fp4_s, ref_sf_s, ref_gs_s = _ref_fused_gated_rmsnorm_nvfp4(
            hidden[row_slice],
            gate[row_slice],
            weight,
            num_heads=nh,
            head_dim=hd,
            scale_layout="linear",
            dynamic_global_scale=True,
        )
        torch.testing.assert_close(gs_out[row_slice], ref_gs_s, rtol=1e-4, atol=1e-4)
        assert float((fp4_out[row_slice] == ref_fp4_s).float().mean().item()) >= 0.995
        assert float((sf_lin[row_slice] == ref_sf_s).float().mean().item()) >= 0.995
    assert int(sf_lin[m:].sum().item()) == 0


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_mixed_magnitude_head_and_subnormal_inverse_rms():
    device = _current_cuda_device()
    hidden = torch.zeros((6, 64), dtype=torch.bfloat16, device=device)
    hidden[0, 0] = 2.0**64
    hidden[0, 1:] = 2.0**-80
    hidden[1].fill_(2.0**-130)  # inv_rms = 2^130 is not representable in FP32.
    # Row 2 is all zero. NaN poisons a whole head, but +/-Inf only its coordinate.
    hidden[3:, 1] = torch.tensor(
        [float("nan"), float("inf"), -float("inf")], dtype=hidden.dtype, device=device
    )
    gate = torch.zeros_like(hidden)
    weight = torch.full((64,), 2.0**126, dtype=hidden.dtype, device=device)
    weight[0] = 0.0
    opts = dict(eps=0.0, norm_before_gate=True, gate_activation="sigmoid")
    ref_y, ref_fp4, ref_sf, ref_gs = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=1,
        head_dim=64,
        dynamic_global_scale=True,
        **opts,
    )
    y = torch.empty_like(hidden)
    fp4 = torch.empty_like(ref_fp4)
    sf = torch.empty_like(ref_sf)
    gs = torch.empty_like(ref_gs)
    launch_fused_gated_rmsnorm_nvfp4(
        hidden, gate, weight, fp4, sf, global_scale_out=gs, normed_out=y, **opts
    )
    assert y[0, 0] == 0
    assert (y[0, 1:] == 2.0**-16).all()
    assert gs[0] == 176160768.0
    assert (y[1, 1:] == 2.0**125).all()
    torch.testing.assert_close(y, ref_y, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(gs, ref_gs)
    assert torch.equal(fp4, ref_fp4)
    assert torch.equal(sf, ref_sf)


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize("fp64_norm", [False, True])
def test_gpu_nonfinite_extreme_and_zero_rows(fp64_norm: bool):
    """Check extreme, zero and nonfinite heads in both normalization modes."""
    device = _current_cuda_device()
    m, nh, hd = 7, 4, 128
    k = nh * hd
    hidden = torch.zeros((m, nh, hd), dtype=torch.bfloat16, device=device)
    gate = torch.ones((m, nh, hd), dtype=torch.bfloat16, device=device)
    weight = torch.ones((hd,), dtype=torch.bfloat16, device=device)

    # Row 0: all zeros (with eps=0 -> inv_rms=0 -> deterministic zeros)
    # Mix overflow, underflow and ordinary heads within one warp.
    hidden[1].fill_(2.0**100)
    hidden[1, 1].fill_(2.0**-100)
    hidden[1, 2].fill_(1.0)
    hidden[2].fill_(2.0**-100)
    # Row 3: NaN in head 0, finite in heads 1..3
    hidden[3].fill_(1.0)
    hidden[3, 0, 5] = float("nan")
    # Row 4: +Inf in gate[0, 3]
    hidden[4].fill_(1.0)
    gate[4, 0, 3] = float("inf")
    # Row 5: normal finite
    hidden[5].fill_(1.5)
    # Row 6: mixed zero head 0 + finite heads 1..3 with eps=0 -> head 0 = 0, heads 1..3 valid, GS != 1.0!
    hidden[6, 1:].fill_(2.0)

    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd)
    normed_out = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    fp4_out = torch.full((m, k // 2), 0xAA, dtype=torch.uint8, device=device)
    scale_out = torch.full(sf_shape, 0xAA, dtype=torch.uint8, device=device)
    gs_out = torch.empty((m,), dtype=torch.float32, device=device)

    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale_out=gs_out,
        normed_out=normed_out,
        eps=0.0,
        fp64_norm=fp64_norm,
    )
    torch.cuda.synchronize()

    expected_silu1 = float(F.silu(torch.tensor(1.0)).to(torch.bfloat16).item())

    # Row 0 (all zeros, eps=0): deterministic zero normed_out, fp4, and gs=1.0
    assert float(gs_out[0].item()) == 1.0
    assert torch.isfinite(normed_out[0]).all()
    assert int((normed_out[0] != 0).sum().item()) == 0
    assert int(fp4_out[0].sum().item()) == 0

    # Row 1 (2^100) and Row 2 (2^-100): RMSNorm(c) * silu(1.0)
    for r_idx in (1, 2):
        torch.testing.assert_close(
            normed_out[r_idx].float(),
            torch.full((k,), expected_silu1, device=device),
            rtol=2e-2,
            atol=2e-2,
        )
        assert (
            math.isfinite(float(gs_out[r_idx].item()))
            and float(gs_out[r_idx].item()) > 0.0
        )

    # Row 3 (NaN) & Row 4 (+Inf): gs_out == 1.0, non-finite blocks zeroed, normed_out preserves NaN/+Inf
    assert float(gs_out[3].item()) == 1.0
    assert torch.isnan(normed_out[3, :hd]).all()
    assert (normed_out[3, hd:] == expected_silu1).all()
    assert int(fp4_out[3, : hd // 2].sum().item()) == 0

    assert float(gs_out[4].item()) == 1.0
    assert torch.isposinf(normed_out[4, 3])
    assert int(fp4_out[4, :8].sum().item()) == 0

    # Row 6 (mixed zero head 0 + finite heads 1..3, eps=0): head 0 exact zero, heads 1..3 valid, GS finite & != 1.0
    assert torch.isfinite(normed_out[6]).all()
    assert int((normed_out[6, :hd] != 0).sum().item()) == 0
    torch.testing.assert_close(
        normed_out[6, hd:].float(),
        torch.full((k - hd,), expected_silu1, device=device),
        rtol=2e-2,
        atol=2e-2,
    )
    assert (
        math.isfinite(float(gs_out[6].item()))
        and abs(float(gs_out[6].item()) - 1.0) > 100.0
    )

    # Large epsilon must contribute even when the unscaled sum overflows.
    hidden[1].fill_(2.0**61)
    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale_out=gs_out,
        normed_out=normed_out,
        eps=2.0**122,
        fp64_norm=fp64_norm,
    )
    torch.testing.assert_close(
        normed_out[1].float(),
        torch.full((k,), expected_silu1 / math.sqrt(2.0), device=device),
        rtol=0.01,
        atol=0.0,
    )

    # Static zero / negative / NaN global_scale emits deterministic zeros.
    for bad_gs_val in (0.0, -3.0, float("nan")):
        bad_gs = torch.tensor([bad_gs_val], dtype=torch.float32, device=device)
        fp4_bad = torch.full((m, k // 2), 0x55, dtype=torch.uint8, device=device)
        sf_bad = torch.full(sf_shape, 0x55, dtype=torch.uint8, device=device)
        launch_fused_gated_rmsnorm_nvfp4(
            hidden[5:6].expand(m, nh, hd).contiguous(),
            gate[5:6].expand(m, nh, hd).contiguous(),
            weight,
            fp4_bad,
            sf_bad,
            global_scale=bad_gs,
            fp64_norm=fp64_norm,
        )
        torch.cuda.synchronize()
        assert int(fp4_bad.sum().item()) == 0
        assert int(sf_bad.sum().item()) == 0


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_consumer_pdl_default_and_prepared_launch(monkeypatch):
    device = _current_cuda_device()
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    clear_fused_gated_rmsnorm_nvfp4_cache()
    config = dict(max_m=1, num_heads=1, head_dim=64, gate_activation="sigmoid")
    off = compile_fused_gated_rmsnorm_nvfp4(**config)
    assert off.use_pdl is False

    hidden = torch.ones((1, 64), dtype=torch.bfloat16, device=device)
    gate = torch.zeros_like(hidden)
    weight = torch.ones((64,), dtype=hidden.dtype, device=device)
    gs = torch.tensor([12.0], dtype=torch.float32, device=device)
    fp4 = torch.empty((1, 32), dtype=torch.uint8, device=device)
    sf = torch.empty((128, 4), dtype=torch.uint8, device=device)

    def run(**kwargs):
        fp4.zero_()
        sf.fill_(0xAA)
        launch_fused_gated_rmsnorm_nvfp4(
            hidden,
            gate,
            weight,
            fp4,
            sf,
            global_scale=gs,
            gate_activation="sigmoid",
            **kwargs,
        )
        # Each value rounds to 0.5: block scale 1, E2M1 code 7 for +6.
        assert (fp4 == 0x77).all()
        assert (sf[0] == 0x38).all()
        assert not sf[1:].any()

    # Only the disabled specialization is warm. A default launch must reuse it.
    with kernel_resolution_guard("consumer_pdl_off"):
        run()
        run(compiled=off)
    with pytest.raises(ValueError, match="mode flags"):
        run(compiled=off, use_pdl=True)
    on = compile_fused_gated_rmsnorm_nvfp4(**config, use_pdl=True)
    assert on.use_pdl is True
    assert on.programs[0] is not off.programs[0]
    run(use_pdl=True)
    run(compiled=on)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    run(compiled=off)
    for value in ("1", None):
        if value is None:
            monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
        else:
            monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", value)
        clear_fused_gated_rmsnorm_nvfp4_cache()
        warm = compile_fused_gated_rmsnorm_nvfp4(**config, use_pdl=True)
        assert warm.use_pdl is True
        with kernel_resolution_guard("consumer_pdl_on"):
            run()


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_pdl_parity_cuda_graph_5_replays_and_capture_guard():
    import cutlass.cute as cute
    from cutlass import BFloat16, Int32, Int64, Uint32
    from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    device = _current_cuda_device()
    m, nh, hd = 16, 32, 128
    k = nh * hd
    gen = _make_cuda_gen(device, 7070)

    src_hidden = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    weight = (
        torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        + 1.0
    )
    live_rows = torch.tensor([12], dtype=torch.int32, device=device)
    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(m, nh, hd)

    # Real PDL producer that releases dependents early, then finishes writing hidden_buf.
    class _EarlyReleaseCopyProducer:
        def __init__(self, n_vec4: int):
            self.n_vec4 = int(n_vec4)

        @cute.jit
        def __call__(self, src_p, dst_p, stream):
            self.kernel(src_p, dst_p).launch(
                grid=((self.n_vec4 + 255) // 256, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(self, src_p, dst_p):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            idx = bid * Int32(256) + tid
            # Release dependent early before global write; dependent MUST wait via _pdl_wait().
            cute.arch.griddepcontrol_launch_dependents()
            if idx < Int32(self.n_vec4):
                off = Int64(idx) * Int64(16)
                v0, v1, v2, v3 = ld_global_v4_u32(src_p.toint() + off)
                st_global_v4_u32(dst_p.toint() + off, v0, v1, v2, v3)

    n_vec4 = (m * k) // 8
    prod = _EarlyReleaseCopyProducer(n_vec4)
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    with torch.cuda.device(device.index):
        prod_compiled = cute.compile(prod, p_bf16, p_bf16, current_cuda_stream())

    # 1. Serialized reference (use_pdl=False) vs real PDL producer->consumer chain (use_pdl=True).
    hidden_pdl = torch.full_like(src_hidden, -123.0)
    out_off = (
        torch.empty((m, k), dtype=torch.bfloat16, device=device),
        torch.empty((m, k // 2), dtype=torch.uint8, device=device),
        torch.empty(sf_shape, dtype=torch.uint8, device=device),
        torch.empty((m,), dtype=torch.float32, device=device),
    )
    out_on = tuple(t.clone() for t in out_off)

    launch_fused_gated_rmsnorm_nvfp4(
        src_hidden,
        gate,
        weight,
        out_off[1],
        out_off[2],
        global_scale_out=out_off[3],
        normed_out=out_off[0],
        live_rows=live_rows,
        use_pdl=False,
    )
    bundle_on = compile_fused_gated_rmsnorm_nvfp4(
        max_m=m,
        num_heads=nh,
        head_dim=hd,
        emit_normed=True,
        dynamic_global_scale=True,
        has_live_rows=True,
        use_pdl=True,
        device_ordinal=device.index,
    )
    with torch.cuda.device(device.index):
        prod_compiled(
            make_ptr(
                BFloat16,
                int(src_hidden.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                BFloat16,
                int(hidden_pdl.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            current_cuda_stream(),
        )
    launch_fused_gated_rmsnorm_nvfp4(
        hidden_pdl,
        gate,
        weight,
        out_on[1],
        out_on[2],
        global_scale_out=out_on[3],
        normed_out=out_on[0],
        live_rows=live_rows,
        compiled=bundle_on,
    )
    torch.cuda.synchronize()
    for a, b in zip(out_off, out_on):
        assert torch.equal(a, b)

    # 2. Freeze kernel resolution, capture CUDA Graph, replay 5x with mutating inputs/live_rows.
    g_hidden = src_hidden.clone()
    g_gate = gate.clone()
    g_live = torch.tensor([m], dtype=torch.int32, device=device)
    g_normed = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    g_fp4 = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    g_sf = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    g_gs = torch.empty((m,), dtype=torch.float32, device=device)

    with kernel_resolution_guard("cuda_graph_replay"):
        launch_fused_gated_rmsnorm_nvfp4(
            g_hidden,
            g_gate,
            weight,
            g_fp4,
            g_sf,
            global_scale_out=g_gs,
            normed_out=g_normed,
            live_rows=g_live,
            compiled=bundle_on,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_fused_gated_rmsnorm_nvfp4(
                g_hidden,
                g_gate,
                weight,
                g_fp4,
                g_sf,
                global_scale_out=g_gs,
                normed_out=g_normed,
                live_rows=g_live,
                compiled=bundle_on,
            )

        for new_live in (16, 10, 4, 0, 13):
            g_hidden.copy_(
                torch.randn(
                    (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
                )
            )
            g_gate.copy_(
                torch.randn(
                    (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
                )
            )
            g_live.fill_(new_live)
            graph.replay()
            torch.cuda.synchronize()

            ref_n, ref_f, ref_s, ref_g = _ref_fused_gated_rmsnorm_nvfp4(
                g_hidden,
                g_gate,
                weight,
                num_heads=nh,
                head_dim=hd,
                dynamic_global_scale=True,
                live_rows=g_live,
            )
            torch.testing.assert_close(g_gs, ref_g, rtol=1e-4, atol=1e-4)
            sf_lin = _unswizzle_scales_128x4(g_sf, m=m, total_k=k)
            ref_sf_lin = _unswizzle_scales_128x4(ref_s, m=m, total_k=k)
            if new_live < m:
                assert int((g_normed[new_live:] != 0).sum().item()) == 0
                assert int(g_fp4[new_live:].sum().item()) == 0
            if new_live > 0:
                torch.testing.assert_close(
                    g_normed[:new_live].float(),
                    ref_n[:new_live].float(),
                    rtol=2e-2,
                    atol=2e-2,
                )
                assert (
                    float((g_fp4[:new_live] == ref_f[:new_live]).float().mean().item())
                    >= 0.995
                )
                assert (
                    float(
                        (sf_lin[:new_live] == ref_sf_lin[:new_live])
                        .float()
                        .mean()
                        .item()
                    )
                    >= 0.995
                )
            assert int(sf_lin[new_live:].sum().item()) == 0

    # 3. DeferredCuTeKernel capture contract: unresolved fails during capture;
    # after materializing _resolved, capture and replay with the SAME bundle succeeds.
    from b12x._lib.compile_plan import DeferredCuTeKernel, attach_programs

    real_key = program_keys(bundle_on)[0]
    deferred_wrapper = DeferredCuTeKernel(real_key, ("deferred_capture_test",))
    deferred_bundle = dataclasses.replace(bundle_on, _kernels=(deferred_wrapper,))
    attach_programs(deferred_bundle, deferred_wrapper)

    bad_deferred_graph = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="cannot lazily resolve a DeferredCuTeKernel"
    ):
        with torch.cuda.graph(bad_deferred_graph):
            launch_fused_gated_rmsnorm_nvfp4(
                g_hidden,
                g_gate,
                weight,
                g_fp4,
                g_sf,
                global_scale_out=g_gs,
                normed_out=g_normed,
                live_rows=g_live,
                compiled=deferred_bundle,
            )

    # Materialize wrapper (as load_programs does) without replacing it in bundle._kernels.
    object.__setattr__(deferred_wrapper, "_resolved", bundle_on._kernels[0])
    d_normed = torch.empty_like(g_normed)
    d_fp4 = torch.empty_like(g_fp4)
    d_sf = torch.empty_like(g_sf)
    d_gs = torch.empty_like(g_gs)
    launch_fused_gated_rmsnorm_nvfp4(
        g_hidden,
        g_gate,
        weight,
        d_fp4,
        d_sf,
        global_scale_out=d_gs,
        normed_out=d_normed,
        live_rows=g_live,
        compiled=deferred_bundle,
    )
    torch.cuda.synchronize()
    mat_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mat_graph):
        launch_fused_gated_rmsnorm_nvfp4(
            g_hidden,
            g_gate,
            weight,
            d_fp4,
            d_sf,
            global_scale_out=d_gs,
            normed_out=d_normed,
            live_rows=g_live,
            compiled=deferred_bundle,
        )
    # Overwrite all output bytes with bitwise complement (int16/int32/uint8 for
    # CUDA bitwise_not dispatch) before replay to prove replay writes every byte.
    torch.bitwise_not(g_normed.view(torch.int16), out=d_normed.view(torch.int16))
    torch.bitwise_not(g_fp4, out=d_fp4)
    torch.bitwise_not(g_sf, out=d_sf)
    torch.bitwise_not(g_gs.view(torch.int32), out=d_gs.view(torch.int32))
    mat_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(d_normed.view(torch.int16), g_normed.view(torch.int16))
    assert torch.equal(d_fp4, g_fp4)
    assert torch.equal(d_sf, g_sf)
    assert torch.equal(d_gs.view(torch.int32), g_gs.view(torch.int32))

    # 4. Fail-closed capture guard rejects cold compile during CUDA graph capture.
    clear_fused_gated_rmsnorm_nvfp4_cache()
    bad_graph = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="cannot cold-compile during CUDA graph capture"
    ):
        with torch.cuda.graph(bad_graph):
            compile_fused_gated_rmsnorm_nvfp4(
                max_m=m,
                num_heads=nh,
                head_dim=hd,
                scale_layout="linear",
                use_pdl=False,
                device_ordinal=device.index,
            )


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
def test_gpu_parity_against_b12x_bf16_to_fp4_tma():
    """End-to-end swizzled NVFP4 parity against b12x Bf16ToFp4TmaKernel."""
    from b12x.quantization.nvfp4._impl import (
        allocate_bf16_to_fp4_tma_outputs,
        compile_bf16_to_fp4_tma,
    )

    device = _current_cuda_device()
    m, nh, hd = 16, 32, 128
    k = nh * hd
    rows_pad = align_up(m, 128)
    gen = _make_cuda_gen(device, 8080)

    hidden = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    weight = (
        torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        + 1.0
    )

    ref_normed, _, _, _ = _ref_fused_gated_rmsnorm_nvfp4(
        hidden, gate, weight, num_heads=nh, head_dim=hd, dynamic_global_scale=True
    )
    amax = float(ref_normed.float().abs().max().item())
    gs = torch.tensor(
        [(448.0 * 6.0) / max(amax, 1e-3)], dtype=torch.float32, device=device
    )

    normed_padded = torch.zeros((rows_pad, k), dtype=torch.bfloat16, device=device)
    normed_padded[:m].copy_(ref_normed)
    with torch.cuda.device(device.index):
        tma_outs = allocate_bf16_to_fp4_tma_outputs(rows_pad, k, device=device)
        tma_runner = compile_bf16_to_fp4_tma(rows_pad, k, liveness_strategy="packed")
        tma_runner(normed_padded, gs, tma_outs.packed_a_flat, tma_outs.scale_flat)

    fp4_fused = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_fused = torch.full((rows_pad, k // 16), 0xEE, dtype=torch.uint8, device=device)
    launch_fused_gated_rmsnorm_nvfp4(
        hidden, gate, weight, fp4_fused, sf_fused, global_scale=gs
    )
    torch.cuda.synchronize()

    dq_fused = _dequant_nvfp4(
        fp4_fused,
        sf_fused,
        m=m,
        total_k=k,
        scale_layout="swizzled_128x4",
        global_scale=gs,
    )
    dq_tma = _dequant_nvfp4(
        tma_outs.packed_a_storage[0, :m, :],
        tma_outs.scale_storage,
        m=m,
        total_k=k,
        scale_layout="swizzled_128x4",
        global_scale=gs,
    )
    cos = float(
        F.cosine_similarity(dq_fused.reshape(1, -1), dq_tma.reshape(1, -1)).item()
    )
    assert cos >= 0.9998
    rel_l2 = float(((dq_fused - dq_tma).norm() / dq_tma.norm().clamp(min=1e-6)).item())
    assert rel_l2 <= 0.03
    assert int(_unswizzle_scales_128x4(sf_fused, m=m, total_k=k)[m:].sum().item()) == 0


def test_cpu_dynamic_grid_exec_cache_and_is_supported(monkeypatch):
    """Verify dynamic grid_x helper, _EXEC_CACHE sharing across max_m, and is_supported()."""
    from unittest.mock import patch

    from b12x._lib.compile_plan import ProgramKey, program_keys
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot
    from b12x._lib.utils import pdl
    from b12x.quantization.nvfp4 import _fused_gated_rmsnorm_nvfp4 as mod

    k_swz = FusedGatedRmsNormNvfp4Kernel(
        max_m=4096, num_heads=32, head_dim=128, scale_layout="swizzled_128x4"
    )
    k_lin = FusedGatedRmsNormNvfp4Kernel(
        max_m=4096, num_heads=32, head_dim=128, scale_layout="linear"
    )
    assert k_swz.grid_ctas_for(1) == 128
    assert k_swz.grid_ctas_for(128) == 128
    assert k_swz.grid_ctas_for(5000) == 4096
    assert k_lin.grid_ctas_for(1) == 1
    assert k_lin.grid_ctas_for(16) == 16
    assert k_lin.grid_ctas_for(5000) == 4096

    # is_supported() must reject invalid ordinals/bools and gate on is_b12x() and has_cutlass_dsl().
    assert mod.is_supported(True) is False
    assert mod.is_supported(-1) is False
    assert mod.is_supported(99) is False
    with (
        patch.object(mod, "is_b12x", return_value=True),
        patch.object(mod, "has_cutlass_dsl", return_value=False),
    ):
        assert mod.is_supported() is False
    with (
        patch.object(mod, "is_b12x", return_value=True),
        patch.object(mod, "has_cutlass_dsl", return_value=True),
    ):
        assert mod.is_supported() is True

    # Two bundles with different max_m (16 vs 4096) share one _EXEC_CACHE compile
    # and omit grid_ctas from compile_spec.
    class _FakeExec:
        __b12x_programs__ = (
            ProgramKey("cute", "fused_gated_rmsnorm_nvfp4_exec_sentinel", "test"),
        )

    captured_specs = []

    def _fake_compile(*args, **kwargs):
        captured_specs.append(kwargs["compile_spec"])
        return _FakeExec()

    mod.clear_fused_gated_rmsnorm_nvfp4_cache()
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    try:
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(pdl, "get_sm_version", return_value=120),
            patch.object(mod, "b12x_compile", side_effect=_fake_compile),
            patch.object(mod, "_check_blackwell_capability"),
            patch.object(mod, "_forbid_cold_compile_during_capture"),
        ):
            b16 = mod.compile_fused_gated_rmsnorm_nvfp4(
                max_m=16, num_heads=32, head_dim=128, device_ordinal=0
            )
            b4096 = mod.compile_fused_gated_rmsnorm_nvfp4(
                max_m=4096, num_heads=32, head_dim=128, device_ordinal=0, use_pdl=False
            )
            assert len(captured_specs) == 1
            monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
            b16_on = mod.compile_fused_gated_rmsnorm_nvfp4(
                max_m=16, num_heads=32, head_dim=128, device_ordinal=0
            )
        assert b16_on.use_pdl and not b16.use_pdl
        assert b16_on.programs[0] is not b16.programs[0]
        assert '"grid_ctas"' not in captured_specs[0].json_key
        assert b16.programs[0] is b4096.programs[0]
        assert program_keys(b4096) == _FakeExec.__b12x_programs__

        snap = program_cache_snapshot()
        assert id(mod._KERNEL_CACHE) in snap
        assert id(mod._EXEC_CACHE) in snap
        removed = evict_unretained(frozenset())
        assert removed >= 2
        with mod._CACHE_LOCK:
            assert len(mod._KERNEL_CACHE) == 0
            assert len(mod._EXEC_CACHE) == 0
    finally:
        mod.clear_fused_gated_rmsnorm_nvfp4_cache()


@pytest.fixture
def cpu_compile_plan(monkeypatch):
    from b12x._lib import compiler
    from b12x._lib.compile_plan import plan_compilations
    from b12x._lib.utils import pdl
    from b12x.quantization.nvfp4 import _fused_gated_rmsnorm_nvfp4 as mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        pdl, "get_sm_version", lambda ordinal: 120 if ordinal == 0 else 80
    )
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    monkeypatch.setattr(
        compiler, "_device_arch_key", lambda ordinal=None: ("cuda", (12, 0), 128)
    )
    monkeypatch.setattr(mod, "_EXEC_CACHE", {})
    monkeypatch.setattr(mod, "_KERNEL_CACHE", {})
    with plan_compilations() as planned:
        yield planned


def test_cpu_consumer_pdl_selection_and_validation(cpu_compile_plan, monkeypatch):
    config = dict(max_m=1, num_heads=1, head_dim=64, device_ordinal=0)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    off = compile_fused_gated_rmsnorm_nvfp4(**config)
    on = compile_fused_gated_rmsnorm_nvfp4(**config, use_pdl=True)
    assert off.use_pdl is False and on.use_pdl is True
    assert program_keys(off) != program_keys(on)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL")
    assert program_keys(compile_fused_gated_rmsnorm_nvfp4(**config)) == program_keys(on)
    assert program_keys(
        compile_fused_gated_rmsnorm_nvfp4(**config, use_pdl=False)
    ) == program_keys(off)
    assert cpu_compile_plan == set(program_keys(on) + program_keys(off))

    # Empty launches validate the prepared mode without accessing a GPU.
    h = torch.empty((0, 64), dtype=torch.bfloat16)
    weight = torch.ones(64, dtype=h.dtype)
    fp4 = torch.empty((0, 32), dtype=torch.uint8)
    sf = torch.empty((0, 4), dtype=torch.uint8)
    args = (h, h, weight, fp4, sf)
    gs = torch.ones(1)
    launch_fused_gated_rmsnorm_nvfp4(*args, global_scale=gs, compiled=off)
    with pytest.raises(ValueError, match="mode flags"):
        launch_fused_gated_rmsnorm_nvfp4(
            *args, global_scale=gs, compiled=on, use_pdl=False
        )
    for invalid in (0, 1, "false"):
        with pytest.raises(TypeError, match="use_pdl"):
            compile_fused_gated_rmsnorm_nvfp4(**config, use_pdl=invalid)
        with pytest.raises(TypeError, match="use_pdl"):
            launch_fused_gated_rmsnorm_nvfp4(
                *args, global_scale=gs, compiled=off, use_pdl=invalid
            )


def test_cpu_cold_planning_keeps_deferred_kernels_out_of_caches(cpu_compile_plan):
    from b12x._lib.compile_plan import DeferredCuTeKernel
    from b12x.quantization.nvfp4 import _fused_gated_rmsnorm_nvfp4 as mod

    bundle = compile_fused_gated_rmsnorm_nvfp4(
        max_m=16, num_heads=32, head_dim=128, device_ordinal=0
    )
    (kernel,) = bundle.programs
    assert isinstance(kernel, DeferredCuTeKernel)
    assert mod._is_unresolved_deferred_kernel(kernel)
    assert cpu_compile_plan
    assert cpu_compile_plan == set(program_keys(bundle))
    assert not mod._EXEC_CACHE
    assert not mod._KERNEL_CACHE


def _captured_graph_kernel_grid_dims(
    graph: torch.cuda.CUDAGraph,
) -> list[tuple[int, int]]:
    """Inspect CUDA graph kernel node grid dimensions via cuda.bindings.driver."""
    import cuda.bindings.driver as cuda

    raw_graph = graph.raw_cuda_graph()
    cu_graph = cuda.CUgraph(raw_graph)
    err, nodes, num_nodes = cuda.cuGraphGetNodes(cu_graph, 0)
    assert err == cuda.CUresult.CUDA_SUCCESS
    if num_nodes == 0:
        return []
    err, nodes, _ = cuda.cuGraphGetNodes(cu_graph, num_nodes)
    assert err == cuda.CUresult.CUDA_SUCCESS
    grids: list[tuple[int, int]] = []
    for node in nodes:
        err, node_type = cuda.cuGraphNodeGetType(node)
        assert err == cuda.CUresult.CUDA_SUCCESS
        if node_type == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err, params = cuda.cuGraphKernelNodeGetParams(node)
            assert err == cuda.CUresult.CUDA_SUCCESS
            grids.append((int(params.gridDimX), int(params.gridDimY)))
    return grids


@pytest.mark.skipif(not _has_sm120(), reason="Requires Blackwell SM120 GPU")
@pytest.mark.parametrize(
    "scale_layout,nh,expected_grid",
    [
        ("swizzled_128x4", 32, (128, 1)),
        ("linear", 32, (1, 1)),
        ("swizzled_128x4", 129, (128, 5)),
    ],
)
def test_gpu_capacity_bundle_max_m_4096_m1_dynamic_grid(
    scale_layout: str, nh: int, expected_grid: tuple[int, int]
):
    """Check runtime row count and split K passes on a capacity bundle."""
    device = _current_cuda_device()
    m, hd = 1, 128
    k = nh * hd
    gen = _make_cuda_gen(device, 9100 + expected_grid[0])

    hidden = torch.randn(
        (m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen
    )
    gate = torch.randn((m, nh, hd), dtype=torch.bfloat16, device=device, generator=gen)
    weight = (
        torch.randn((hd,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
        + 1.0
    )
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(
        m, nh, hd, scale_layout=scale_layout
    )
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    sf_out = torch.full(sf_shape, 0xCC, dtype=torch.uint8, device=device)

    bundle = compile_fused_gated_rmsnorm_nvfp4(
        max_m=4096,
        num_heads=nh,
        head_dim=hd,
        scale_layout=scale_layout,
        device_ordinal=device.index,
    )

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        launch_fused_gated_rmsnorm_nvfp4(
            hidden,
            gate,
            weight,
            fp4_out,
            sf_out,
            global_scale=gs,
            scale_layout=scale_layout,
            compiled=bundle,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        launch_fused_gated_rmsnorm_nvfp4(
            hidden,
            gate,
            weight,
            fp4_out,
            sf_out,
            global_scale=gs,
            scale_layout=scale_layout,
            compiled=bundle,
        )

    assert _captured_graph_kernel_grid_dims(graph) == [expected_grid]

    with torch.cuda.stream(stream):
        fp4_out.zero_()
        sf_out.fill_(0xCC)
        graph.replay()
    stream.synchronize()

    ref_normed, ref_fp4, ref_sf, _ = _ref_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        num_heads=nh,
        head_dim=hd,
        eps=1e-6,
        gate_activation="silu",
        norm_before_gate=True,
        scale_layout=scale_layout,
        global_scale=gs,
    )
    dq = _dequant_nvfp4(
        fp4_out, sf_out, m=m, total_k=k, scale_layout=scale_layout, global_scale=gs
    )
    dq_ref = _dequant_nvfp4(
        ref_fp4, ref_sf, m=m, total_k=k, scale_layout=scale_layout, global_scale=gs
    )
    cos = float(F.cosine_similarity(dq.reshape(1, -1), dq_ref.reshape(1, -1)).item())
    assert cos >= 0.9999
    assert (
        float(
            F.cosine_similarity(
                dq.reshape(1, -1), ref_normed.float().reshape(1, -1)
            ).item()
        )
        >= 0.995
    )
    if scale_layout == "swizzled_128x4":
        assert (
            int(_unswizzle_scales_128x4(sf_out, m=m, total_k=k)[m:].sum().item()) == 0
        )
