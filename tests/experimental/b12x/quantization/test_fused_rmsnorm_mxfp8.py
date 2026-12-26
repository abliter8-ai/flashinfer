"""CPU contract and SM120 GPU parity tests for FusedRmsNormMxfp8Kernel."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass._mlir.dialects import nvvm
from cutlass.cute.runtime import from_dlpack

from b12x._lib.utils.device import current_cuda_stream
from b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 import (
    FUSED_RMSNORM_MXFP8_BLOCK_SIZE,
    FUSED_RMSNORM_MXFP8_MAX_K,
    FUSED_RMSNORM_MXFP8_MAX_M,
    FUSED_RMSNORM_MXFP8_MIN_K,
    FUSED_RMSNORM_MXFP8_ROW_TILE,
    FusedRmsNormMxfp8Kernel,
    FusedRmsNormMxfp8Outputs,
    ScaleLayout,
    _FP8_E4M3_MAX,
    _UE8M0_ONE,
    _check_aliasing,
    _narrow_f32,
    allocate_fused_rmsnorm_mxfp8_outputs,
    compile_fused_rmsnorm_mxfp8,
    fused_rmsnorm_mxfp8,
    is_supported,
    mxfp8_scale_shape,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM120 FusedRmsNormMxfp8Kernel tests")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().double().flatten()
    bf = b.detach().cpu().double().flatten()
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item()) / denom


# =============================================================================
# Independent CPU / PyTorch Reference Oracle (Bit-Exact UE8M0 & Layout)
# =============================================================================


def ue8m0_from_amax_cpu(amax: float) -> int:
    """Pure-Python exact mirror of ``_ue8m0_from_amax_exact`` (zero rounding error)."""
    v = float(struct.unpack("<f", struct.pack("<f", float(amax)))[0])
    if math.isnan(v) or v == 0.0:
        return _UE8M0_ONE
    if math.isinf(v):
        return 254
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    biased_exp = (bits >> 23) & 0xFF
    mant = bits & 0x007FFFFF
    raw_sb = biased_exp + (1 if mant > 0x600000 else 0)
    if raw_sb <= 8:
        return 0
    return raw_sb - 8


def inv_scale_from_ue8m0_cpu(scale_byte: int) -> float:
    """Exact FP32 ``1 / 2^(scale_byte - 127)`` mirror of ``_inv_scale_from_ue8m0_exact``."""
    sb = int(scale_byte) & 0xFF
    if sb == 254:
        bits = 0x00400000
    elif sb == 0:
        bits = 0x7F000000
    else:
        bits = (254 - sb) << 23
    return float(torch.tensor(bits, dtype=torch.int32).view(torch.float32).item())


def swizzle_mxfp8_scales_128x4_cpu(scale_rows_u8: torch.Tensor) -> torch.Tensor:
    """Pack ``[M, K//32]`` uint8 scales into canonical ``(1, row_tiles, k_tiles, 32, 4, 4)``."""
    m, groups_k = (int(s) for s in scale_rows_u8.shape)
    row_tiles = (m + FUSED_RMSNORM_MXFP8_ROW_TILE - 1) // FUSED_RMSNORM_MXFP8_ROW_TILE
    k_tiles = (groups_k + 3) // 4
    padded_m = row_tiles * FUSED_RMSNORM_MXFP8_ROW_TILE
    padded_g = k_tiles * 4
    padded = torch.full((padded_m, padded_g), _UE8M0_ONE, dtype=torch.uint8)
    if m > 0:
        padded[:m, :groups_k] = scale_rows_u8.detach().cpu().to(torch.uint8)
    # Physical layout: (1, row_tiles, k_tiles, 32, 4, 4) where
    # offset = tile_m*(k_tiles*512) + tile_k*512 + row32*16 + row4*4 + k4.
    reshaped = padded.view(row_tiles, 4, 32, k_tiles, 4)
    swizzled = reshaped.permute(0, 3, 2, 1, 4).contiguous().unsqueeze(0)
    return swizzled


def fused_rmsnorm_mxfp8_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    min_amax: float = 0.0,
    scale_layout: ScaleLayout = "swizzled_128x4",
    emit_normed: bool = False,
    emit_scale_rows: bool = False,
) -> FusedRmsNormMxfp8Outputs:
    """Independent CPU reference oracle for ``fused_rmsnorm_mxfp8``."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got {tuple(x.shape)}")
    m, k = (int(s) for s in x.shape)
    groups_k = k // FUSED_RMSNORM_MXFP8_BLOCK_SIZE
    eps_f32 = _narrow_f32(eps, "eps")
    if eps_f32 < 0.0:
        raise ValueError(f"eps must be nonnegative in float32, got {eps}")
    woff_f32 = _narrow_f32(weight_offset, "weight_offset")
    min_amax_f32 = _narrow_f32(min_amax, "min_amax")
    if min_amax_f32 < 0.0:
        raise ValueError(f"min_amax must be >= 0.0, got {min_amax}")

    x_cpu = x.detach().cpu()
    w_f32 = weight.detach().cpu().float() + woff_f32
    if residual is not None:
        res_out = (x_cpu.float() + residual.detach().cpu().float()).to(x_cpu.dtype)
        h_f32 = res_out.float()
    else:
        res_out = None
        h_f32 = x_cpu.float()

    y_f32 = torch.empty((m, k), dtype=torch.float32)
    for r in range(m):
        hr = h_f32[r]
        if bool(torch.isnan(hr).any().item()):
            y_f32[r] = float("nan")
        elif bool(torch.isinf(hr).any().item()):
            y_f32[r] = hr * 0.0 * w_f32
        else:
            h64 = hr.double()
            rms = math.sqrt((h64 * h64).mean().item() + eps_f32)
            inv_rms = 1.0 / rms if rms else 0.0
            y_f32[r] = (h64 * inv_rms).float() * w_f32

    normed_out = y_f32.to(x_cpu.dtype) if emit_normed else None
    q_out = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full((m, groups_k), _UE8M0_ONE, dtype=torch.uint8)

    for r in range(m):
        for g in range(groups_k):
            blk = y_f32[r, g * 32 : (g + 1) * 32]
            if bool(torch.isnan(blk).any().item()):
                sb = _UE8M0_ONE
            else:
                bamax = float(blk.abs().max().item())
                if min_amax_f32 > 0.0:
                    bamax = max(bamax, min_amax_f32)
                sb = ue8m0_from_amax_cpu(bamax)
            scale_rows[r, g] = sb
            inv_s = inv_scale_from_ue8m0_cpu(sb)
            scaled = blk * inv_s
            clamped = torch.where(
                torch.isnan(scaled),
                scaled,
                scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX),
            )
            q_out[r, g * 32 : (g + 1) * 32] = clamped.to(torch.float8_e4m3fn)

    scale_out = (
        swizzle_mxfp8_scales_128x4_cpu(scale_rows)
        if scale_layout == "swizzled_128x4"
        else scale_rows.clone()
    )
    return FusedRmsNormMxfp8Outputs(
        q_out=q_out,
        scale_out=scale_out,
        residual_out=res_out,
        normed_out=normed_out,
        scale_rows_out=scale_rows if emit_scale_rows else None,
    )


def dequantize_mxfp8_cpu(
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    scale_layout: ScaleLayout = "swizzled_128x4",
) -> torch.Tensor:
    """Dequantize MXFP8 ``(q_out, scale_out)`` to FP32 on CPU for verification."""
    q_cpu = q_out.detach().cpu().float()
    m, k = (int(s) for s in q_cpu.shape)
    groups_k = k // FUSED_RMSNORM_MXFP8_BLOCK_SIZE
    s_u8 = scale_out.detach().cpu().view(torch.uint8)
    if scale_layout == "linear":
        sr = s_u8.reshape(m, groups_k)
    else:
        row_tiles = (
            m + FUSED_RMSNORM_MXFP8_ROW_TILE - 1
        ) // FUSED_RMSNORM_MXFP8_ROW_TILE
        k_tiles = (groups_k + 3) // 4
        sw = s_u8.reshape(1, row_tiles, k_tiles, 32, 4, 4)[0]
        # Inverse of permute(0, 3, 2, 1, 4): (row_tiles, k_tiles, 32, 4, 4) -> (row_tiles, 4, 32, k_tiles, 4)
        sr = sw.permute(0, 3, 2, 1, 4).reshape(row_tiles * 128, k_tiles * 4)[
            :m, :groups_k
        ]
    exps = sr.to(torch.int32) - 127
    scales = torch.ldexp(torch.ones_like(exps, dtype=torch.float32), exps)
    return (q_cpu.view(m, groups_k, 32) * scales.unsqueeze(-1)).reshape(m, k)


# =============================================================================
# CPU-Safe Contract, UE8M0 Math, Swizzle, AST, Aliasing, and Oracle Tests
# =============================================================================


def test_ue8m0_exact_subnormal_and_swizzle_contracts_cpu() -> None:
    """Verify exact UE8M0 scale math across full float32 range and 128x4 swizzle round-trip."""
    # Exact powers of two * 448.0 -> exact exponents.
    assert ue8m0_from_amax_cpu(0.0) == _UE8M0_ONE
    assert ue8m0_from_amax_cpu(float("nan")) == _UE8M0_ONE
    assert ue8m0_from_amax_cpu(float("inf")) == 254
    assert ue8m0_from_amax_cpu(448.0) == 127
    assert ue8m0_from_amax_cpu(448.0 * 2.0) == 128
    assert ue8m0_from_amax_cpu(448.0 * 0.5) == 126
    assert ue8m0_from_amax_cpu(448.0 * 1.0001) == 128
    # Subnormal / minimum-scale cutoff and immediate float32 neighbors vs exact Fraction oracle!
    from fractions import Fraction
    import struct

    def _nextafter_f32(val: float, delta_ulps: int) -> float:
        bits = struct.unpack("<I", struct.pack("<f", val))[0]
        return float(struct.unpack("<f", struct.pack("<I", bits + delta_ulps))[0])

    def _exact_ue8m0_oracle(val: float) -> int:
        # Exact minimal E in [-127, 127] such that Fraction(val) <= 448 * 2^E.
        fv = Fraction(val)
        for e in range(-127, 128):
            bound = Fraction(448) * (Fraction(2) ** e)
            if fv <= bound:
                return e + 127
        return 254

    min_cut = 448.0 * (2.0**-127)
    for test_v in (
        _nextafter_f32(min_cut, -1),
        min_cut,
        _nextafter_f32(min_cut, +1),
        448.0 * (2.0**-130),
        448.0 * (2.0**-126),
        _nextafter_f32(448.0, -1),
        448.0,
        _nextafter_f32(448.0, +1),
        torch.finfo(torch.float32).max,
    ):
        assert ue8m0_from_amax_cpu(test_v) == _exact_ue8m0_oracle(test_v)
    assert ue8m0_from_amax_cpu(min_cut) == 0
    assert ue8m0_from_amax_cpu(_nextafter_f32(min_cut, +1)) == 1
    assert ue8m0_from_amax_cpu(torch.finfo(torch.float32).max) == 247

    # Exact bit-level inv_scale round-trip across [0, 254].
    assert inv_scale_from_ue8m0_cpu(127) == 1.0
    assert inv_scale_from_ue8m0_cpu(128) == 0.5
    assert inv_scale_from_ue8m0_cpu(126) == 2.0
    assert inv_scale_from_ue8m0_cpu(0) == 2.0**127
    assert inv_scale_from_ue8m0_cpu(254) == 2.0**-127

    # Swizzle 128x4 shape + padding (UE8M0 1.0 = 0x7F) + dequantize round-trip.
    assert mxfp8_scale_shape(0, 192) == (1, 0, 2, 32, 4, 4)
    assert mxfp8_scale_shape(0, 192, scale_layout="linear") == (0, 6)
    assert mxfp8_scale_shape(1, 64, scale_layout="swizzled_128x4") == (
        1,
        1,
        1,
        32,
        4,
        4,
    )
    assert mxfp8_scale_shape(133, 7168, scale_layout="swizzled_128x4") == (
        1,
        2,
        56,
        32,
        4,
        4,
    )
    assert mxfp8_scale_shape(133, 7168, scale_layout="linear") == (133, 224)

    sr = torch.randint(100, 150, (5, 2), dtype=torch.uint8)
    sw = swizzle_mxfp8_scales_128x4_cpu(sr)
    assert sw.shape == (1, 1, 1, 32, 4, 4)
    # Padded k4 slots (2, 3) and padded rows (5..127) must be exact 0x7F!
    assert int((sw[0, 0, 0, :5, 0, 2:] == _UE8M0_ONE).all().item()) == 1
    assert int((sw[0, 0, 0, 5:, 0, :] == _UE8M0_ONE).all().item()) == 1
    assert int((sw[0, 0, 0, :, 1:, :] == _UE8M0_ONE).all().item()) == 1


def test_ast_pdl_x_load_is_coherent_cpu() -> None:
    tree = ast.parse(inspect.getsource(FusedRmsNormMxfp8Kernel))
    (dispatch,) = (
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "cutlass.const_expr(self.use_pdl)"
        and node.orelse
    )
    for branch, source, expected in (
        (dispatch.body, "x_ptr", "ld_global_v2_u32"),
        (dispatch.orelse, "x_ptr", "ld_global_nc_v2_u32"),
        (tree.body, "residual", "ld_global_v2_u32"),
    ):
        loads = [
            call.func.id
            for stmt in branch
            for call in ast.walk(stmt)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id.startswith("ld_global")
            and call.args
            and any(
                isinstance(arg, ast.Name) and arg.id == source
                for arg in ast.walk(call.args[0])
            )
        ]
        assert loads == [expected]


def test_ast_pdl_smem_bounds_and_aliasing_cpu() -> None:
    """Verify PDL AST ordering, constructor bounds, and aliasing rules."""
    mod_path = Path(inspect.getfile(FusedRmsNormMxfp8Kernel))
    tree = ast.parse(mod_path.read_text(), filename=str(mod_path))
    waits: list[int] = []
    launches: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "FusedRmsNormMxfp8Kernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Call) and isinstance(
                            sub.func, ast.Attribute
                        ):
                            if sub.func.attr == "griddepcontrol_wait":
                                waits.append(sub.lineno)
                            elif sub.func.attr == "griddepcontrol_launch_dependents":
                                launches.append(sub.lineno)
    assert len(waits) == 1 and len(launches) == 1 and waits[0] < launches[0]

    # Constructor & parameter bounds.
    with pytest.raises(ValueError, match="k must be"):
        FusedRmsNormMxfp8Kernel(k=32)
    with pytest.raises(ValueError, match="k must be"):
        FusedRmsNormMxfp8Kernel(k=FUSED_RMSNORM_MXFP8_MAX_K + 64)
    with pytest.raises(ValueError, match="k must be"):
        FusedRmsNormMxfp8Kernel(k=96)
    with pytest.raises(ValueError, match="act_dtype"):
        FusedRmsNormMxfp8Kernel(k=256, act_dtype="float32")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scale_layout"):
        FusedRmsNormMxfp8Kernel(k=256, scale_layout="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="redundant with scale_layout"):
        FusedRmsNormMxfp8Kernel(k=256, scale_layout="linear", emit_scale_rows=True)
    with pytest.raises(ValueError, match="redundant with scale_layout"):
        allocate_fused_rmsnorm_mxfp8_outputs(
            4, 256, device="cpu", scale_layout="linear", emit_scale_rows=True
        )
    with pytest.raises(ValueError, match="m must be"):
        mxfp8_scale_shape(FUSED_RMSNORM_MXFP8_MAX_M + 1, 64)
    with pytest.raises(ValueError, match="finite"):
        _narrow_f32(float("nan"), "eps")
    with pytest.raises(ValueError, match="overflows float32"):
        _narrow_f32(1e300, "eps")

    # Aliasing guard permits ONLY exact outputs.residual_out is residual;
    # rejects view_as(residual), x is residual, and partial overlap!
    buf = torch.zeros((64,), dtype=torch.bfloat16)
    res = buf[:32]
    res_view = res.view_as(res)
    partial = buf[16:48]
    other = buf[32:64]
    x_in = torch.zeros((32,), dtype=torch.bfloat16)
    _check_aliasing(
        (("outputs.residual_out", res), ("outputs.normed_out", other)),
        (("x", x_in), ("residual", res)),
        allow_inplace_residual=True,
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _check_aliasing((("a", res), ("b", partial)), ())
    with pytest.raises(ValueError, match="must not overlap input"):
        _check_aliasing(
            (("outputs.residual_out", res_view),),
            (("residual", res),),
            allow_inplace_residual=True,
        )
    with pytest.raises(ValueError, match="must not overlap input"):
        _check_aliasing(
            (("outputs.residual_out", res),),
            (("x", res), ("residual", res)),
            allow_inplace_residual=True,
        )
    with pytest.raises(ValueError, match="must not overlap input"):
        _check_aliasing(
            (("outputs.residual_out", partial),),
            (("residual", res),),
            allow_inplace_residual=True,
        )


def test_reference_oracle_and_compile_guards_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU reference oracle, frozen/capture guards, and Prepared handle validation."""
    import b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 as mod
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        ProgramKey,
        _planning_artifacts,
        load_programs,
    )
    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )

    # 1. CPU reference oracle sanity: residual + Gemma weight_offset + dequant parity.
    gen = torch.Generator(device="cpu").manual_seed(42)
    x = torch.randn((4, 128), generator=gen, dtype=torch.bfloat16)
    res = torch.randn((4, 128), generator=gen, dtype=torch.bfloat16)
    w = torch.randn((128,), generator=gen, dtype=torch.bfloat16) * 0.2
    ref = fused_rmsnorm_mxfp8_reference(
        x,
        w,
        residual=res,
        eps=1e-6,
        weight_offset=1.0,
        scale_layout="swizzled_128x4",
        emit_normed=True,
        emit_scale_rows=True,
    )
    assert ref.residual_out is not None and ref.normed_out is not None
    assert ref.scale_rows_out is not None
    deq = dequantize_mxfp8_cpu(ref.q_out, ref.scale_out, scale_layout="swizzled_128x4")
    assert _cosine_sim(deq, ref.normed_out.float()) >= 0.998

    # 2. Frozen guard, target-device capture guard, cache key isolation, and lazy neg check.
    mod._compile_fused_rmsnorm_mxfp8_cached.cache_clear()
    seen_specs: list[tuple[str, int, tuple]] = []
    entered_ordinals: list[int] = []

    class _DummyRaw:
        __b12x_programs__ = ()
        __b12x_dependencies__ = ()

    def _fake_compile(kernel, *args, compile_spec, **kwargs):
        seen_specs.append(
            (compile_spec.kernel_id, compile_spec.version, compile_spec.hash_key)
        )
        return _DummyRaw()

    class _TrackCtx:
        def __init__(self, ordinal: int):
            self.ordinal = ordinal

        def __enter__(self):
            entered_ordinals.append(self.ordinal)
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: _TrackCtx(ordinal))

    with kernel_resolution_guard():
        with pytest.raises(KernelResolutionFrozenError):
            compile_fused_rmsnorm_mxfp8(0, 2048, use_pdl=False)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA stream capture"):
        compile_fused_rmsnorm_mxfp8(1, 2048, use_pdl=False)
    assert entered_ordinals == [1]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Cold compile rejects unsupported non-SM12x GPUs before invoking CuTe compilation.
    monkeypatch.setattr(mod, "is_supported", lambda device=None: False)
    with pytest.raises(RuntimeError, match="SM120/SM121"):
        compile_fused_rmsnorm_mxfp8(0, 2048, use_pdl=False)
    assert len(seen_specs) == 0

    monkeypatch.setattr(mod, "is_supported", lambda device=None: True)
    p0 = compile_fused_rmsnorm_mxfp8(
        0, 2048, scale_layout="swizzled_128x4", use_pdl=False
    )
    assert not p0.fp64_norm
    assert load_programs(p0) is p0
    compile_fused_rmsnorm_mxfp8(0, 2048, scale_layout="swizzled_128x4", use_pdl=True)
    compile_fused_rmsnorm_mxfp8(0, 2048, scale_layout="linear", use_pdl=True)
    assert len(seen_specs) == 3
    assert len({s[2] for s in seen_specs}) == 3

    key = ProgramKey("cute", "fused_rmsnorm_mxfp8")
    monkeypatch.setattr(
        mod, "b12x_compile", lambda *args, **kwargs: DeferredCuTeKernel(key, (key,))
    )
    planned = compile_fused_rmsnorm_mxfp8(0, 64, use_pdl=False)
    assert tuple(_planning_artifacts(planned)) == (key,)

    # Prepared handle rejects wrong device/shape/dtype and redundant linear scale_rows.
    with pytest.raises(ValueError, match="does not match prepared cuda:0"):
        p0.run(
            torch.zeros((1, 2048), dtype=torch.bfloat16),
            torch.zeros((2048,), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="redundant with scale_layout"):
        compile_fused_rmsnorm_mxfp8(
            0, 2048, scale_layout="linear", emit_scale_rows=True, use_pdl=False
        )
    assert isinstance(is_supported("cpu"), bool) and not is_supported("cpu")

    # _require_tensor rejects lazy neg views.
    neg_view = torch.tensor([1.0 + 2.0j], dtype=torch.complex64).conj().imag
    with pytest.raises(ValueError, match="lazy neg/conj"):
        mod._require_tensor(neg_view, "weight", (torch.float32,), torch.device("cpu"))

    mod._compile_fused_rmsnorm_mxfp8_cached.cache_clear()


# =============================================================================
# SM120 GPU Parity, Extreme Range, Poisoned Padding, PDL & CUDA-Graph Tests
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("m", [0, 1, 4, 16, 133])
@pytest.mark.parametrize("k", [64, 2048, 3072, 4096, 5120, 7168, 8192])
@pytest.mark.parametrize("scale_layout", ["swizzled_128x4", "linear"])
def test_gpu_shape_and_layout_parity_with_poisoned_padding(
    m: int, k: int, scale_layout: str
) -> None:
    """Verify exact MXFP8 parity and 0x7F padding overwrite of 0xFF-poisoned scales."""
    device = _require_sm120()
    gen = torch.Generator(device="cpu").manual_seed(1000 + m * 31 + k)
    x = (torch.randn((m, k), generator=gen) * 1.5).to(torch.bfloat16).to(device)
    w = (torch.randn((k,), generator=gen) * 0.5 + 1.0).to(torch.bfloat16).to(device)

    outs = allocate_fused_rmsnorm_mxfp8_outputs(
        m,
        k,
        device=device,
        act_dtype=torch.bfloat16,
        scale_layout=scale_layout,  # type: ignore[arg-type]
        scale_dtype=torch.uint8,
        emit_normed=True,
        emit_scale_rows=(scale_layout == "swizzled_128x4"),
    )
    # Poison scale buffers with 0xFF (E8M0 NaN) to prove active + padded bytes are written!
    outs.scale_out.fill_(0xFF)
    if outs.scale_rows_out is not None:
        outs.scale_rows_out.fill_(0xFF)

    fused_rmsnorm_mxfp8(
        x,
        w,
        eps=1e-6,
        scale_layout=scale_layout,  # type: ignore[arg-type]
        emit_normed=True,
        emit_scale_rows=(scale_layout == "swizzled_128x4"),
        outputs=outs,
        use_pdl=False,
    )
    torch.cuda.synchronize(device)

    if m == 0:
        assert outs.q_out.shape == (0, k)
        return

    ref = fused_rmsnorm_mxfp8_reference(
        x,
        w,
        eps=1e-6,
        scale_layout=scale_layout,  # type: ignore[arg-type]
        emit_normed=True,
        emit_scale_rows=(scale_layout == "swizzled_128x4"),
    )
    # Verify ZERO 0xFF poison survives anywhere in scale_out (active OR padded rows/K)!
    assert not bool((outs.scale_out.view(torch.uint8) == 0xFF).any().item())
    # Exact scale byte match (allow at most 1-block boundary sensitivity on 1e-7 rsqrt ULP).
    got_s = outs.scale_out.cpu().view(torch.uint8)
    ref_s = ref.scale_out.view(torch.uint8)
    sf_match = float((got_s == ref_s).float().mean().item())
    assert sf_match >= 0.995, f"scale match {sf_match:.4f} < 0.995 for M={m}, K={k}"
    # Verify every padded byte in swizzled_128x4 is exact 0x7F!
    if scale_layout == "swizzled_128x4":
        row_tiles = (m + 127) // 128
        groups_k = k // 32
        k_tiles = (groups_k + 3) // 4
        sw = got_s.reshape(1, row_tiles, k_tiles, 32, 4, 4)[0]
        unsw = sw.permute(0, 3, 2, 1, 4).reshape(row_tiles * 128, k_tiles * 4)
        if m < row_tiles * 128:
            assert bool((unsw[m:, :] == _UE8M0_ONE).all().item())
        if groups_k < k_tiles * 4:
            assert bool((unsw[:, groups_k:] == _UE8M0_ONE).all().item())
    # Verify dequantized MXFP8 parity vs reference.
    deq_got = dequantize_mxfp8_cpu(
        outs.q_out, outs.scale_out, scale_layout=scale_layout
    )  # type: ignore[arg-type]
    deq_ref = dequantize_mxfp8_cpu(ref.q_out, ref.scale_out, scale_layout=scale_layout)  # type: ignore[arg-type]
    assert _cosine_sim(deq_got, deq_ref) >= 0.9999
    assert outs.normed_out is not None and ref.normed_out is not None
    torch.testing.assert_close(
        outs.normed_out.cpu(), ref.normed_out, atol=2e-2, rtol=2e-2
    )
    if outs.scale_rows_out is not None:
        assert ref.scale_rows_out is not None
        got_sr = outs.scale_rows_out.cpu().view(torch.uint8)
        ref_sr = ref.scale_rows_out.view(torch.uint8)
        assert not bool((got_sr == 0xFF).any().item())
        sr_match = float((got_sr == ref_sr).float().mean().item())
        assert sr_match >= 0.995, (
            f"scale_rows_out match {sr_match:.4f} < 0.995 for M={m}, K={k}"
        )


@torch.inference_mode()
@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("inplace_residual", [False, True])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_gpu_residual_gemma_fp16_fp32w_e8m0_cross_product(
    act_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    inplace_residual: bool,
    scale_dtype: torch.dtype,
) -> None:
    """Verify fused residual (in-place & out-of-place), Gemma offset, FP16/BF16, FP32 weights, E8M0."""
    device = _require_sm120()
    m, k = 17, 3072
    gen = torch.Generator(device="cpu").manual_seed(777)
    x = torch.randn((m, k), generator=gen, dtype=act_dtype).to(device)
    res_init = torch.randn((m, k), generator=gen, dtype=act_dtype).to(device)
    res = res_init.clone()
    w = (torch.randn((k,), generator=gen) * 0.25).to(weight_dtype).to(device)

    outs = allocate_fused_rmsnorm_mxfp8_outputs(
        m,
        k,
        device=device,
        act_dtype=act_dtype,
        scale_layout="swizzled_128x4",
        scale_dtype=scale_dtype,
        fuse_residual=True,
        emit_normed=True,
    )
    if inplace_residual:
        outs.residual_out = res

    ref = fused_rmsnorm_mxfp8_reference(
        x,
        w,
        residual=res_init,
        eps=1e-5,
        weight_offset=1.0,
        min_amax=1e-4,
        scale_layout="swizzled_128x4",
        emit_normed=True,
    )
    fused_rmsnorm_mxfp8(
        x,
        w,
        residual=res,
        eps=1e-5,
        weight_offset=1.0,
        min_amax=1e-4,
        scale_layout="swizzled_128x4",
        scale_dtype=scale_dtype,
        emit_normed=True,
        outputs=outs,
        use_pdl=False,
    )
    torch.cuda.synchronize(device)
    assert outs.residual_out is not None and ref.residual_out is not None
    assert torch.equal(outs.residual_out.cpu(), ref.residual_out)
    deq_got = dequantize_mxfp8_cpu(
        outs.q_out, outs.scale_out, scale_layout="swizzled_128x4"
    )
    deq_ref = dequantize_mxfp8_cpu(
        ref.q_out, ref.scale_out, scale_layout="swizzled_128x4"
    )
    assert _cosine_sim(deq_got, deq_ref) >= 0.9999


def _range_inputs(k: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Include overflow of just the sum, overflow of individual squares, and
    # a BF16 subnormal whose inverse RMS cannot be represented in FP32.
    values = [1.0, 2.04e17, 2.0**60, 1e20, 1e30, 2.0**-70, 2.0**-130, 0.0, 1.0, 1.0]
    x = torch.tensor(values, dtype=torch.bfloat16)[:, None].expand(-1, k).clone()
    x[-2, -1] = float("nan")
    x[-1, 33] = float("inf")
    return x, torch.ones(k, dtype=torch.bfloat16)


@pytest.mark.parametrize("k", [3072, 5120, 7168])
@pytest.mark.parametrize("eps", [0.0, 2.0**-149, 1e-6, torch.finfo(torch.float32).max])
def test_cpu_default_norm_range_contract(k: int, eps: float) -> None:
    x, w = _range_inputs(k)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        fused_rmsnorm_mxfp8(x, w, eps=eps)
    ref = fused_rmsnorm_mxfp8_reference(x, w, eps=eps, emit_normed=True)
    y = ref.normed_out
    assert y is not None
    for row, h in enumerate(x[:-3, 0].tolist()):
        expected = h / math.hypot(h, math.sqrt(eps))
        expected_bf16 = torch.full_like(y[row], expected, dtype=torch.float32).to(
            y.dtype
        )
        assert torch.equal(y[row], expected_bf16)
    assert (y[3:5] > 0.97).all()
    assert (y[-3] == 0).all()
    assert y[-2].isnan().all()
    assert y[-1, 33].isnan() and (y[-1] == 0).sum() == k - 1


@torch.inference_mode()
@pytest.mark.parametrize("k", [3072, 5120, 7168])
@pytest.mark.parametrize("eps", [0.0, 2.0**-149, 1e-6, torch.finfo(torch.float32).max])
def test_gpu_default_norm_range_parity(k: int, eps: float) -> None:
    device = _require_sm120()
    x, w = _range_inputs(k)
    ref = fused_rmsnorm_mxfp8_reference(x, w, eps=eps, emit_normed=True)
    got = fused_rmsnorm_mxfp8(x.to(device), w.to(device), eps=eps, emit_normed=True)
    assert got.normed_out is not None and ref.normed_out is not None
    torch.testing.assert_close(
        got.normed_out.cpu(), ref.normed_out, rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        got.q_out.cpu().float(), ref.q_out.float(), rtol=0, atol=0, equal_nan=True
    )
    assert torch.equal(got.scale_out.cpu(), ref.scale_out)


@torch.inference_mode()
def test_gpu_fp64_zero_row_without_eps() -> None:
    device = _require_sm120()
    x = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
    got = fused_rmsnorm_mxfp8(
        x, torch.ones_like(x[0]), eps=0, emit_normed=True, fp64_norm=True
    )
    assert got.normed_out is not None and (got.normed_out == 0).all()
    assert (got.q_out.float() == 0).all()
    assert (got.scale_out == _UE8M0_ONE).all()


@torch.inference_mode()
def test_gpu_extreme_magnitudes_underflow_overflow_nan_inf_and_huge_eps() -> None:
    """Verify two-regime RMSNorm on 2^-70, 2^-130, 1.5e38, mixed-magnitude, NaN, Inf, eps=FLT_MAX."""
    device = _require_sm120()
    k = 2048
    w = torch.ones((k,), dtype=torch.bfloat16, device=device)

    # 1. Mixed extreme rows in one batch (normal, all-zero, 2^-70 underflow, 2^-120 subnormal,
    #    1e30 overflow, mixed 1e30+1.0, NaN row, +Inf row).
    x = torch.zeros((8, k), dtype=torch.bfloat16)
    gen = torch.Generator(device="cpu").manual_seed(999)
    x[0] = torch.randn((k,), generator=gen, dtype=torch.bfloat16)
    x[1].zero_()
    x[2].fill_(2.0**-70)
    x[3].fill_(2.0**-120)
    x[4].fill_(1.0e30)
    x[5].fill_(1.0)
    x[5, 0] = 1.0e30
    x[6] = torch.randn((k,), generator=gen, dtype=torch.bfloat16)
    x[6, 17] = float("nan")
    x[7] = torch.randn((k,), generator=gen, dtype=torch.bfloat16)
    x[7, 33] = float("inf")
    x = x.to(device)

    ref = fused_rmsnorm_mxfp8_reference(x, w, eps=1e-6, emit_normed=True)
    got = fused_rmsnorm_mxfp8(x, w, eps=1e-6, emit_normed=True, fp64_norm=True)
    torch.cuda.synchronize(device)

    # Rows 0..5: all finite and match reference closely!
    deq_got = dequantize_mxfp8_cpu(got.q_out, got.scale_out)
    deq_ref = dequantize_mxfp8_cpu(ref.q_out, ref.scale_out)
    assert bool(torch.isfinite(deq_got[:6]).all().item())
    for r in (0, 2, 4, 5):
        assert _cosine_sim(deq_got[r], deq_ref[r]) >= 0.999
    assert bool((deq_got[1] == 0.0).all().item())
    # Row 6 (NaN): all outputs NaN!
    assert bool(torch.isnan(deq_got[6]).all().item())
    # Row 7 (+Inf at index 33): index 33 is NaN, other blocks finite 0!
    assert math.isnan(float(deq_got[7, 33].item()))
    assert bool((deq_got[7, 64:] == 0.0).all().item())

    # 2. Huge eps = FLT_MAX with extreme inputs must remain finite and match reference!
    fmax = torch.finfo(torch.float32).max
    x_huge = torch.full((2, k), 1.0e20, dtype=torch.bfloat16, device=device)
    got_huge = fused_rmsnorm_mxfp8(
        x_huge, w, eps=fmax, emit_normed=True, fp64_norm=True
    )
    torch.cuda.synchronize(device)
    deq_huge = dequantize_mxfp8_cpu(got_huge.q_out, got_huge.scale_out)
    assert bool(torch.isfinite(deq_huge).all().item())

    # 3. Single-rounding FP64 extreme-path test: K=64, eps=1, h[0]=2^100, h[32]=2^-50, w[32]=+inf
    #    must NOT flush h[32]/norm_scale to 0 (producing NaN); must produce +inf and scale_byte 254!
    x_ext = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
    x_ext[0, 0] = 2.0**100
    x_ext[0, 32] = 2.0**-50
    w_ext = torch.ones((64,), dtype=torch.float32, device=device)
    w_ext[32] = float("inf")
    ref_ext = fused_rmsnorm_mxfp8_reference(
        x_ext, w_ext, eps=1.0, scale_layout="linear"
    )
    got_ext = fused_rmsnorm_mxfp8(
        x_ext, w_ext, eps=1.0, scale_layout="linear", fp64_norm=True
    )
    torch.cuda.synchronize(device)
    assert torch.equal(
        got_ext.scale_out.cpu().view(torch.uint8), ref_ext.scale_out.view(torch.uint8)
    )
    assert int(got_ext.scale_out[0, 1].item()) == 254

    # 4. Correctly rounded FP64 rsqrt test: K=64, x=1, eps=2^-23, w=448 + 2^-16 -> exact scale match!
    x_rs = torch.ones((1, 64), dtype=torch.bfloat16, device=device)
    w_rs = torch.full((64,), 448.0 + 2.0**-16, dtype=torch.float32, device=device)
    ref_rs = fused_rmsnorm_mxfp8_reference(
        x_rs, w_rs, eps=2.0**-23, scale_layout="linear"
    )
    got_rs = fused_rmsnorm_mxfp8(
        x_rs, w_rs, eps=2.0**-23, scale_layout="linear", fp64_norm=True
    )
    torch.cuda.synchronize(device)
    assert torch.equal(
        got_rs.scale_out.cpu().view(torch.uint8), ref_rs.scale_out.view(torch.uint8)
    )

    # 5. Direct +/-Inf store assertions on residual_out and normed_out (non-saturating cvt.rn).
    for dt in (torch.bfloat16, torch.float16):
        x_inf = torch.zeros((1, 64), dtype=dt, device=device)
        x_inf[0, 0] = float("inf")
        x_inf[0, 1] = float("-inf")
        res_zero = torch.zeros_like(x_inf)
        w_one = torch.ones((64,), dtype=torch.float32, device=device)
        out_res_inf = fused_rmsnorm_mxfp8(
            x_inf,
            w_one,
            residual=res_zero,
            eps=1.0,
            scale_layout="linear",
            fp64_norm=True,
        )
        torch.cuda.synchronize(device)
        assert out_res_inf.residual_out is not None
        assert bool(torch.isposinf(out_res_inf.residual_out[0, 0]).item())
        assert bool(torch.isneginf(out_res_inf.residual_out[0, 1]).item())

        x_ninf = torch.zeros((1, 64), dtype=dt, device=device)
        x_ninf[0, 0] = 1.0
        x_ninf[0, 32] = 1.0
        x_ninf[0, 33] = -1.0
        w_ninf = torch.ones((64,), dtype=torch.float32, device=device)
        w_ninf[32] = float("inf")
        w_ninf[33] = float("inf")
        out_ninf = fused_rmsnorm_mxfp8(
            x_ninf,
            w_ninf,
            eps=1.0,
            scale_layout="linear",
            emit_normed=True,
            fp64_norm=True,
        )
        torch.cuda.synchronize(device)
        assert out_ninf.normed_out is not None
        assert bool(torch.isposinf(out_ninf.normed_out[0, 32]).item())
        assert bool(torch.isneginf(out_ninf.normed_out[0, 33]).item())


@torch.inference_mode()
def test_gpu_pdl_and_sub_capacity_cuda_graph_5_replays() -> None:
    """Verify PDL OFF vs ON 0-ULP parity and 5-replay sub-capacity CUDA Graph under frozen guard."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = _require_sm120()
    max_m, runtime_m, k = 256, 37, 7168
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    x = torch.randn((max_m, k), generator=gen, dtype=torch.bfloat16).to(device)
    res = torch.randn((max_m, k), generator=gen, dtype=torch.bfloat16).to(device)
    w = (torch.randn((k,), generator=gen) * 0.5 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )

    # 1. PDL OFF vs ON bit-exact 0-ULP parity.
    out_off = fused_rmsnorm_mxfp8(
        x, w, residual=res, runtime_m=runtime_m, emit_normed=True, use_pdl=False
    )
    out_on = fused_rmsnorm_mxfp8(
        x, w, residual=res, runtime_m=runtime_m, emit_normed=True, use_pdl=True
    )
    torch.cuda.synchronize(device)
    assert torch.equal(
        out_on.q_out[:runtime_m].view(torch.uint8),
        out_off.q_out[:runtime_m].view(torch.uint8),
    )
    assert torch.equal(
        out_on.scale_out[0, :1].view(torch.uint8),
        out_off.scale_out[0, :1].view(torch.uint8),
    )
    assert out_on.residual_out is not None and out_off.residual_out is not None
    assert torch.equal(
        out_on.residual_out[:runtime_m], out_off.residual_out[:runtime_m]
    )
    assert out_on.normed_out is not None and out_off.normed_out is not None
    assert torch.equal(out_on.normed_out[:runtime_m], out_off.normed_out[:runtime_m])

    # 2. Capture sub-capacity CUDA Graph (PDL ON) and replay 5 times under frozen guard.
    live_x = x.clone()
    live_res = res.clone()
    outs = allocate_fused_rmsnorm_mxfp8_outputs(
        max_m,
        k,
        device=device,
        act_dtype=torch.bfloat16,
        scale_layout="swizzled_128x4",
        fuse_residual=True,
        emit_normed=True,
    )
    # Warmup compile before capture.
    fused_rmsnorm_mxfp8(
        live_x,
        w,
        residual=live_res,
        runtime_m=runtime_m,
        emit_normed=True,
        outputs=outs,
        use_pdl=True,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with kernel_resolution_guard():
            with torch.cuda.graph(graph):
                fused_rmsnorm_mxfp8(
                    live_x,
                    w,
                    residual=live_res,
                    runtime_m=runtime_m,
                    emit_normed=True,
                    outputs=outs,
                    use_pdl=True,
                )
        torch.cuda.synchronize(device)

        with kernel_resolution_guard():
            for step_i in range(5):
                s_gen = torch.Generator(device="cpu").manual_seed(5000 + step_i)
                live_x.copy_(
                    torch.randn((max_m, k), generator=s_gen, dtype=torch.bfloat16).to(
                        device
                    )
                )
                live_res.copy_(
                    torch.randn((max_m, k), generator=s_gen, dtype=torch.bfloat16).to(
                        device
                    )
                )
                outs.scale_out.fill_(0xFF)
                torch.cuda.synchronize(device)

                graph.replay()
                torch.cuda.synchronize(device)

                ref = fused_rmsnorm_mxfp8_reference(
                    live_x[:runtime_m],
                    w,
                    residual=live_res[:runtime_m],
                    emit_normed=True,
                )
                assert outs.residual_out is not None and ref.residual_out is not None
                assert torch.equal(
                    outs.residual_out[:runtime_m].cpu(), ref.residual_out
                )
                # Active 128-row tile [0:1] must have zero 0xFF poison!
                assert not bool(
                    (outs.scale_out[0, :1].view(torch.uint8) == 0xFF).any().item()
                )
                deq_got = dequantize_mxfp8_cpu(
                    outs.q_out[:runtime_m], outs.scale_out[:, :1]
                )
                deq_ref = dequantize_mxfp8_cpu(ref.q_out, ref.scale_out)
                assert _cosine_sim(deq_got, deq_ref) >= 0.9999
    finally:
        graph.reset()


@cute.kernel
def _delayed_x_copy(src: cute.Tensor, x: cute.Tensor):
    # Release before the stores so a consumer missing its wait can read poison.
    cute.arch.griddepcontrol_launch_dependents()
    for _ in cutlass.range_constexpr(4):
        nvvm.nanosleep(cutlass.Int32(250_000).ir_value())
    row = cute.arch.block_idx()[0]
    col = cute.arch.thread_idx()[0]
    x[row, col] = src[row, col]


@cute.jit
def _produce_x(src: cute.Tensor, x: cute.Tensor, stream: cuda.CUstream):
    _delayed_x_copy(src, x).launch(
        grid=(src.shape[0], 1, 1), block=(src.shape[1], 1, 1), stream=stream
    )


@torch.inference_mode()
def test_gpu_pdl_producer_consumer_cuda_graph() -> None:
    device = _require_sm120()
    src = torch.ones((16, 256), dtype=torch.bfloat16, device=device)
    x = torch.empty_like(src)
    weight = torch.ones(256, dtype=src.dtype, device=device)
    args = from_dlpack(src), from_dlpack(x)
    produce = cute.compile(_produce_x, *args, current_cuda_stream())
    produce(*args, current_cuda_stream())
    out = fused_rmsnorm_mxfp8(x, weight, eps=0.0, use_pdl=True)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            produce(*args, current_cuda_stream())
            fused_rmsnorm_mxfp8(x, weight, eps=0.0, outputs=out, use_pdl=True)

        # Move the active blocks each replay, keeping RMS exactly 0.5.
        for start in (0, 96, 192):
            src.zero_()
            src[:, start : start + 64].fill_(1.0)
            x.fill_(float("nan"))
            graph.replay()
            ref = fused_rmsnorm_mxfp8_reference(src, weight, eps=0.0)
            assert torch.equal(
                out.q_out.cpu().view(torch.uint8), ref.q_out.view(torch.uint8)
            )
            assert torch.equal(out.scale_out.cpu(), ref.scale_out)
    finally:
        graph.reset()


@pytest.mark.parametrize("fp64_norm", [False, True])
def test_inv_rms_non_power_of_two_k_cuda(fp64_norm: bool) -> None:
    device = _require_sm120()

    # 2624 * 175**2 is exact in FP32. Division by K gives 30625 and eps
    # rounds away. One ULP above 1.0 after normalization doubles every scale.
    x1 = torch.full((1, 2624), 175.0, dtype=torch.bfloat16, device=device)
    w1 = torch.empty((2624,), dtype=torch.float32, device=device)
    w1[0::2] = 448.0
    w1[1::2] = 3.0 * (2.0**-11)
    out1 = fused_rmsnorm_mxfp8(
        x1, w1, eps=1e-6, scale_layout="linear", emit_normed=True, fp64_norm=fp64_norm
    )
    torch.cuda.synchronize(device)
    ref1 = fused_rmsnorm_mxfp8_reference(
        x1, w1, eps=1e-6, scale_layout="linear", emit_normed=True
    )
    assert torch.equal(
        out1.scale_out.cpu().view(torch.uint8), ref1.scale_out.view(torch.uint8)
    )
    assert torch.equal(out1.q_out.cpu().view(torch.uint8), ref1.q_out.view(torch.uint8))
    assert out1.normed_out is not None and ref1.normed_out is not None
    assert torch.equal(out1.normed_out.cpu(), ref1.normed_out)


def test_fp64_inv_rms_precision_edge_cases_cuda() -> None:
    """Regression tests for exact FP64 inv_rms division and single-rounding normalization."""
    device = _require_sm120()

    # Extreme-magnitude row (3*2^100, 4*2^100) with tiny entry (5*2^-53) and huge
    # weight (2^127): exact FP64 inv_rms rounds element 32 cleanly to 0 before weighting.
    x2 = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
    x2[0, 0] = 3.0 * (2.0**100)
    x2[0, 1] = 4.0 * (2.0**100)
    x2[0, 32] = 5.0 * (2.0**-53)
    w2 = torch.ones((64,), dtype=torch.float32, device=device)
    w2[32] = 2.0**127
    out2 = fused_rmsnorm_mxfp8(
        x2, w2, eps=1.0, scale_layout="linear", emit_normed=True, fp64_norm=True
    )
    torch.cuda.synchronize(device)
    ref2 = fused_rmsnorm_mxfp8_reference(
        x2, w2, eps=1.0, scale_layout="linear", emit_normed=True
    )
    assert torch.equal(
        out2.scale_out.cpu().view(torch.uint8), ref2.scale_out.view(torch.uint8)
    )
    assert torch.equal(out2.q_out.cpu().view(torch.uint8), ref2.q_out.view(torch.uint8))
    assert out2.normed_out is not None and ref2.normed_out is not None
    assert torch.equal(out2.normed_out.cpu(), ref2.normed_out)

    # FP64 row reduction precision (normal & 2^100-scaled): three 2^-12 terms
    # next to 1.0 must not be swallowed in sum-of-squares reduction (would otherwise
    # push weighted element 0 to +inf / scale 254 instead of finite / scale 247).
    for scale_pow in (1.0, 2.0**100):
        x3 = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
        x3[0, 0] = 1.0 * scale_pow
        x3[0, 1] = (2.0**-12) * scale_pow
        x3[0, 2] = (2.0**-12) * scale_pow
        x3[0, 3] = (2.0**-12) * scale_pow
        w3 = torch.ones((64,), dtype=torch.float32, device=device)
        w3[0] = 2.0**125
        out3 = fused_rmsnorm_mxfp8(
            x3,
            w3,
            eps=2.0**-30,
            scale_layout="linear",
            emit_normed=True,
            fp64_norm=True,
        )
        torch.cuda.synchronize(device)
        ref3 = fused_rmsnorm_mxfp8_reference(
            x3, w3, eps=2.0**-30, scale_layout="linear", emit_normed=True
        )
        assert torch.equal(
            out3.scale_out.cpu().view(torch.uint8), ref3.scale_out.view(torch.uint8)
        )
        assert torch.equal(
            out3.q_out.cpu().view(torch.uint8), ref3.q_out.view(torch.uint8)
        )
        assert out3.normed_out is not None and ref3.normed_out is not None
        assert torch.equal(out3.normed_out.cpu(), ref3.normed_out)


@torch.inference_mode()
def test_gpu_prepared_run_direct_dispatch_and_frozen_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PreparedFusedRmsNormMxfp8.run() executes directly without cache lookup under frozen guard."""
    import b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 as mod
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = _require_sm120()
    ordinal = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    m, k = 19, 2048
    gen = torch.Generator(device="cpu").manual_seed(909)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16).to(device)
    res = torch.randn((m, k), generator=gen, dtype=torch.bfloat16).to(device)
    w = (torch.randn((k,), generator=gen) * 0.25 + 1.0).to(
        device=device, dtype=torch.float16
    )

    prepared = compile_fused_rmsnorm_mxfp8(
        ordinal,
        k,
        act_dtype="bfloat16",
        weight_dtype="float16",
        scale_layout="swizzled_128x4",
        fuse_residual=True,
        emit_normed=True,
        emit_scale_rows=True,
        use_pdl=True,
    )
    outs = allocate_fused_rmsnorm_mxfp8_outputs(
        m,
        k,
        device=device,
        act_dtype=torch.bfloat16,
        scale_layout="swizzled_128x4",
        fuse_residual=True,
        emit_normed=True,
        emit_scale_rows=True,
    )
    outs.scale_out.fill_(0xFF)
    assert outs.scale_rows_out is not None
    outs.scale_rows_out.fill_(0xFF)

    # Clear process cache, poison compile entry point, and freeze kernel resolution.
    mod._compile_fused_rmsnorm_mxfp8_cached.cache_clear()
    monkeypatch.setattr(
        mod,
        "compile_fused_rmsnorm_mxfp8",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not recompile")),
    )
    with kernel_resolution_guard():
        ret = prepared.run(x, w, residual=res, eps=1e-6, outputs=outs)
    torch.cuda.synchronize(device)
    assert ret is outs

    ref = fused_rmsnorm_mxfp8_reference(
        x,
        w,
        residual=res,
        eps=1e-6,
        scale_layout="swizzled_128x4",
        emit_normed=True,
        emit_scale_rows=True,
    )
    assert outs.residual_out is not None and ref.residual_out is not None
    assert outs.normed_out is not None and ref.normed_out is not None
    assert ref.scale_rows_out is not None
    assert torch.equal(outs.residual_out.cpu(), ref.residual_out)
    torch.testing.assert_close(
        outs.normed_out.cpu(), ref.normed_out, atol=2e-2, rtol=2e-2
    )
    assert not bool((outs.scale_out.view(torch.uint8) == 0xFF).any().item())
    assert not bool((outs.scale_rows_out.view(torch.uint8) == 0xFF).any().item())
    assert torch.equal(
        outs.scale_rows_out.cpu().view(torch.uint8),
        ref.scale_rows_out.view(torch.uint8),
    )
    deq_got = dequantize_mxfp8_cpu(
        outs.q_out, outs.scale_out, scale_layout="swizzled_128x4"
    )
    deq_ref = dequantize_mxfp8_cpu(
        ref.q_out, ref.scale_out, scale_layout="swizzled_128x4"
    )
    assert _cosine_sim(deq_got, deq_ref) >= 0.9999


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("offset", [1, 2])
def test_cpu_rejects_unaligned_weight_view(dtype: torch.dtype, offset: int) -> None:
    import b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 as mod

    buf = torch.zeros(64 // 4 + 1, dtype=torch.int64, device="cpu").view(dtype)
    w = buf[offset : offset + 64]
    assert w.data_ptr() % 8 == 2 * offset
    with pytest.raises(ValueError, match="weight must be 8-byte aligned"):
        mod._require_tensor(w, "weight", (dtype,), w.device, min_align=8)
    with pytest.raises(ValueError, match="not 8-byte aligned"):
        mod._pointer(w, align=8)
    with pytest.raises(ValueError, match="weight must be 8-byte aligned"):
        fused_rmsnorm_mxfp8(torch.zeros((2, 64), dtype=dtype, device="cpu"), w)


def test_cpu_accepts_four_byte_aligned_fp32_weight_view() -> None:
    import b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 as mod

    x = torch.zeros((2, 64), dtype=torch.bfloat16, device="cpu")
    buf = torch.zeros(64 // 2 + 1, dtype=torch.int64, device="cpu").view(torch.float32)
    w = buf[1:65]
    assert w.data_ptr() % 8 == 4
    mod._require_tensor(w, "weight", (torch.float32,), w.device, min_align=4)
    mod._pointer(w, align=4)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        fused_rmsnorm_mxfp8(x, w)
    with pytest.raises(ValueError, match="eps must be nonnegative"):
        fused_rmsnorm_mxfp8(x, w, eps=-1.0)
