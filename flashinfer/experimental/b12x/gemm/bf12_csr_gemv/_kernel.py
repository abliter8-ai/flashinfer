"""CuTe-DSL kernel and compiled launcher for bit-exact BF12 + CSR GEMV."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
    run_compiled,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import _offline_compile_active
from b12x._lib.utils.pointers import make_ptr

from ._weight import (
    BF12_CHUNK_BYTES,
    BF12_CHUNK_K,
    BF12_MAX_STATIC_SMEM_BYTES,
    BF12_MAX_WARPS_PER_CTA,
    BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP,
    BF12_TILE_N,
    BF12CSRWeight,
    MAX_SINGLE_LAUNCH_M,
    _MAX_INT32,
    _ensure_csr_validated_raw,
    _normalize_and_validate_cuda_stream,
    _parse_cuda_device_string_ordinal,
    _require_exact_int,
    _resolve_validated_stream_int,
    effective_schedule,
    pack_exp_lut_u32,
    schedule_smem_bytes,
    select_schedule,
    stage1_reduction_groups,
    validate_weight_geometry,
)

_MAX_WARPS_PER_CTA = BF12_MAX_WARPS_PER_CTA
_SUPPORTED_OUTPUT_DTYPES = {
    "bfloat16": (torch.bfloat16, BFloat16, 2),
    "float32": (torch.float32, Float32, 4),
}


@dsl_user_op
def _prmt_b32(a: Uint32, b: Uint32, sel: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Uint32(sel).ir_value(loc=loc, ip=ip),
            ],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lop3_ca(mask: Uint32, hi: Uint32, lo: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(mask).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
                Uint32(lo).ir_value(loc=loc, ip=ip),
            ],
            "lop3.b32 $0, $1, $2, $3, 0xca;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_high_bf16_to_f32(entry: Uint32, *, loc=None, ip=None) -> Float32:
    """Interpret bits [31:16] of ``entry`` as BF16 and widen to exact Float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(entry).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 t; and.b32 t, $1, 0xffff0000; mov.b32 $0, t; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_bf16_as_f32(ptr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(ptr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; .reg .u32 t; ld.global.nc.u16 h, [$1]; "
            "cvt.u32.u16 t, h; shl.b32 t, t, 16; mov.b32 $0, t; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i32(ptr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _decode_bf12x4_lut(
    sm4: Uint32,
    nib4: Uint32,
    lut0: Uint32,
    lut1: Uint32,
    lut2: Uint32,
    lut3: Uint32,
):
    """Unpack 4 BF12 weights (4 sm bytes + 4 exponent codes in low 16 bits) into 2 bf16x2 words."""
    sel3 = nib4 & Uint32(0x7777)
    lo4 = _prmt_b32(lut0, lut1, sel3)
    hi4 = _prmt_b32(lut2, lut3, sel3)
    b3 = (nib4 >> Uint32(3)) & Uint32(0x1111)
    mask4 = _prmt_b32(Uint32(0x0000FF00), Uint32(0), b3)
    e4 = _lop3_ca(mask4, hi4, lo4)

    sm_m = sm4 & Uint32(0x7F7F7F7F)
    sm_s = sm4 & Uint32(0x80808080)
    bf01_sm = _prmt_b32(sm_m, sm_s, Uint32(0x5140))
    bf23_sm = _prmt_b32(sm_m, sm_s, Uint32(0x7362))
    e01 = _prmt_b32(e4, Uint32(0), Uint32(0x4140)) << Uint32(7)
    e23 = _prmt_b32(e4, Uint32(0), Uint32(0x4342)) << Uint32(7)
    return (bf01_sm | e01), (bf23_sm | e23)


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((1,), stride=(1,)))


def normalize_output_dtype(dtype: torch.dtype | str | None) -> tuple[str, torch.dtype]:
    if dtype is None:
        return "bfloat16", torch.bfloat16
    if isinstance(dtype, str):
        key = dtype.removeprefix("torch.")
    elif isinstance(dtype, torch.dtype):
        key = str(dtype).removeprefix("torch.")
    else:
        raise TypeError(f"unsupported output_dtype type: {type(dtype).__name__}")
    if key not in _SUPPORTED_OUTPUT_DTYPES:
        raise ValueError(
            f"BF12 + CSR GEMV supports output_dtype bfloat16 or float32, got {dtype!r}"
        )
    return key, _SUPPORTED_OUTPUT_DTYPES[key][0]


def _check_no_neg_views(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor | None = None,
) -> None:
    if x.is_neg():
        raise ValueError("x must not be a lazy negative view")
    if packed_dense.is_neg():
        raise ValueError("packed_dense must not be a lazy negative view")
    if csr_row_ptr.is_neg():
        raise ValueError("csr_row_ptr must not be a lazy negative view")
    if csr_col_val.is_neg():
        raise ValueError("csr_col_val must not be a lazy negative view")
    if out is not None and out.is_neg():
        raise ValueError("out must not be a lazy negative view")


_FORWARD_AD_UNMASK_KEYS = torch._C.DispatchKeySet(
    torch._C.DispatchKey.Autograd
) | torch._C.DispatchKeySet(torch._C.DispatchKey.ADInplaceOrView)


def _has_forward_tangent(tensor: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    if torch.autograd.forward_ad._current_level < 0:
        return False
    inc = torch._C._dispatch_tls_local_include_set()
    exc = torch._C._dispatch_tls_local_exclude_set()
    new_exc = exc - _FORWARD_AD_UNMASK_KEYS
    if new_exc != exc:
        with torch._C._ForceDispatchKeyGuard(inc, new_exc):
            return torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
    return torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None


def _check_autograd_contract(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> None:
    if (
        out is not None
        and not torch.compiler.is_compiling()
        and not statically_known_true(out.numel() == 0)
        and out.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError("Cannot mutate an inference tensor outside inference_mode")
    if _has_forward_tangent(x) or (out is not None and _has_forward_tangent(out)):
        raise RuntimeError(
            "bf12_csr_gemv does not support forward-mode autograd; "
            "pass primal tensors outside dual_level or detach duals"
        )
    if not torch.is_grad_enabled():
        return
    if x.requires_grad or (out is not None and out.requires_grad):
        raise RuntimeError(
            "bf12_csr_gemv does not support autograd; wrap calls in "
            "torch.no_grad() or torch.inference_mode(), or pass detached tensors"
        )


def _check_output_disjoint(
    out: torch.Tensor,
    inputs: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    out_numel = int(out.numel())
    if out_numel == 0:
        return
    out_start = int(out.data_ptr())
    out_end = out_start + out_numel * int(out.element_size())
    for name, tensor in inputs:
        if tensor.device != out.device:
            continue
        t_numel = int(tensor.numel())
        if t_numel == 0:
            continue
        t_start = int(tensor.data_ptr())
        t_end = t_start + t_numel * int(tensor.element_size())
        if out_start < t_end and t_start < out_end:
            raise ValueError(f"out must not overlap read-only tensor {name}")


def _validate_cuda_ordinal(ordinal: object, *, name: str = "device") -> int:
    idx = _require_exact_int(name, ordinal)
    if idx < 0 or idx > 127:
        raise ValueError(f"{name} must be a valid CUDA ordinal in [0, 127], got {idx}")
    if (
        torch.cuda.is_available()
        and not _offline_compile_active()
        and idx >= torch.cuda.device_count()
    ):
        raise ValueError(
            f"{name} ordinal {idx} out of range for {torch.cuda.device_count()} CUDA device(s)"
        )
    return idx


def _validate_lut_word(name: str, value: object) -> int:
    word = _require_exact_int(name, value)
    if not 0 <= word <= 0xFFFFFFFF:
        raise ValueError(f"{name} must fit uint32 [0, 0xFFFFFFFF], got {word}")
    return word


def _validate_lut_outlier_slot(name: str, word: int) -> None:
    if (word >> 24) != 0:
        raise ValueError(
            f"{name} top byte (exp_lut[15]) must be 0 for zero/outlier slot decoding, "
            f"got {word >> 24}"
        )


def _validate_raw_operands(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor | None,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    *,
    expected_n: int,
    expected_k: int,
    expected_output_dtype: torch.dtype,
    expected_device: torch.device,
    expected_max_rows: int | None = None,
    expected_lut_u32: tuple[int, int, int, int] | None = None,
    cuda_stream: object | None = None,
    check_autograd: bool = True,
) -> tuple[tuple[int, int, int, int], int]:
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(packed_dense, torch.Tensor):
        raise TypeError("packed_dense must be a torch.Tensor")
    if not isinstance(csr_row_ptr, torch.Tensor):
        raise TypeError("csr_row_ptr must be a torch.Tensor")
    if not isinstance(csr_col_val, torch.Tensor):
        raise TypeError("csr_col_val must be a torch.Tensor")
    if out is not None and not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")

    luts = (
        _validate_lut_word("lut0", lut0),
        _validate_lut_word("lut1", lut1),
        _validate_lut_word("lut2", lut2),
        _validate_lut_word("lut3", lut3),
    )
    _validate_lut_outlier_slot("lut3", luts[3])
    if expected_lut_u32 is not None and luts != expected_lut_u32:
        raise ValueError("weight exp_lut differs from LUT-specialized preparation")

    if x.device != expected_device:
        raise ValueError("x device differs from the prepared device")
    if (
        packed_dense.device != expected_device
        or csr_row_ptr.device != expected_device
        or csr_col_val.device != expected_device
    ):
        raise ValueError("weight tensors differ from the prepared device")
    if x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("x must be contiguous 2-D bfloat16")
    if x.is_neg():
        raise ValueError("x must not be a lazy negative view")
    if x.shape[1] != expected_k:
        raise ValueError("x shape exceeds its declared preparation geometry")
    if expected_max_rows is not None and x.shape[0] > expected_max_rows:
        raise ValueError("x shape exceeds its declared preparation geometry")
    if x.numel() > 0 and x.data_ptr() % 16 != 0:
        raise ValueError("x must be 16-byte aligned")

    expected_packed = (
        expected_n // BF12_TILE_N,
        expected_k // BF12_CHUNK_K,
        BF12_CHUNK_BYTES,
    )
    if (
        packed_dense.dtype != torch.uint8
        or tuple(packed_dense.shape) != expected_packed
        or not packed_dense.is_contiguous()
        or packed_dense.is_neg()
        or packed_dense.data_ptr() % 32 != 0
    ):
        raise ValueError(
            "packed_dense must be contiguous 32-byte-aligned uint8 matching preparation"
        )
    if (
        csr_row_ptr.dtype != torch.int32
        or tuple(csr_row_ptr.shape) != (expected_n + 1,)
        or not csr_row_ptr.is_contiguous()
        or csr_row_ptr.is_neg()
        or csr_row_ptr.data_ptr() % 4 != 0
    ):
        raise ValueError(
            "csr_row_ptr must be contiguous int32 [N + 1] matching preparation"
        )
    if (
        csr_col_val.dtype != torch.uint32
        or csr_col_val.ndim != 1
        or not csr_col_val.is_contiguous()
        or csr_col_val.is_neg()
        or (csr_col_val.numel() > 0 and csr_col_val.data_ptr() % 4 != 0)
    ):
        raise ValueError("csr_col_val must be contiguous 1-D uint32")
    if csr_col_val.numel() > _MAX_INT32:
        raise ValueError(
            f"csr_col_val length {csr_col_val.numel()} exceeds int32 capacity"
        )

    if out is not None:
        if (
            out.device != expected_device
            or out.dtype != expected_output_dtype
            or tuple(out.shape) != (x.shape[0], expected_n)
            or not out.is_contiguous()
            or out.is_neg()
            or (out.numel() > 0 and out.data_ptr() % 16 != 0)
        ):
            raise ValueError(
                "out must be contiguous 16-byte-aligned storage matching preparation"
            )
        _check_output_disjoint(
            out,
            (
                ("x", x),
                ("packed_dense", packed_dense),
                ("csr_row_ptr", csr_row_ptr),
                ("csr_col_val", csr_col_val),
            ),
        )

    if check_autograd:
        _check_autograd_contract(x, out)
    stream_int = _resolve_validated_stream_int(
        expected_device, cuda_stream, cuda_driver=cuda
    )
    _ensure_csr_validated_raw(
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        expected_n,
        expected_k,
        _stream_int=stream_int,
        _explicit_stream=cuda_stream is not None,
    )
    return luts, stream_int


def validate_schedule(
    schedule: tuple[int, int, int],
) -> tuple[int, int, int]:
    if isinstance(schedule, (str, bytes, bytearray)) or len(schedule) != 3:
        raise ValueError(
            f"schedule must be (warps_per_n, n_groups, smem_m_tiles), got {schedule!r}"
        )
    warps_per_n = _require_exact_int("warps_per_n", schedule[0])
    n_groups = _require_exact_int("n_groups", schedule[1])
    smem_m_tiles = _require_exact_int("smem_m_tiles", schedule[2])
    if warps_per_n <= 0 or n_groups <= 0 or smem_m_tiles <= 0:
        raise ValueError(f"schedule entries must be positive, got {schedule!r}")
    if warps_per_n * n_groups > _MAX_WARPS_PER_CTA:
        raise ValueError(
            f"warps_per_n * n_groups must be <= {_MAX_WARPS_PER_CTA}, got {schedule!r}"
        )
    return warps_per_n, n_groups, smem_m_tiles


def _validate_gemv_inputs_with_stream(
    x: torch.Tensor,
    weight: BF12CSRWeight,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    *,
    cuda_stream: object | None = None,
) -> tuple[torch.dtype, str, int]:
    """Validate operand contracts and resolve the canonical CUDA stream handle once."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")
    weight._validate_structure()
    if x.device.type != "cuda":
        raise ValueError(f"x must reside on a CUDA device, got {x.device}")
    if weight.device != x.device:
        raise ValueError(
            f"weight device {weight.device} differs from x device {x.device}"
        )
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must have dtype bfloat16, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [M, K], got shape {tuple(x.shape)}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if x.is_neg():
        raise ValueError("x must not be a lazy negative view")
    if x.shape[1] != weight.in_features:
        raise ValueError(
            f"x K dimension {x.shape[1]} disagrees with weight in_features {weight.in_features}"
        )
    if x.numel() > 0 and x.data_ptr() % 16 != 0:
        raise ValueError("x must be 16-byte aligned")
    if weight.packed_dense.is_neg():
        raise ValueError("weight.packed_dense must not be a lazy negative view")
    if weight.packed_dense.data_ptr() % 32 != 0:
        raise ValueError("weight.packed_dense must be 32-byte aligned")
    if weight.csr_row_ptr.is_neg():
        raise ValueError("weight.csr_row_ptr must not be a lazy negative view")
    if weight.csr_row_ptr.data_ptr() % 4 != 0:
        raise ValueError("weight.csr_row_ptr must be 4-byte aligned")
    if weight.csr_col_val.is_neg():
        raise ValueError("weight.csr_col_val must not be a lazy negative view")
    if weight.nnz > 0 and weight.csr_col_val.data_ptr() % 4 != 0:
        raise ValueError("weight.csr_col_val must be 4-byte aligned")

    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch.Tensor")
        if output_dtype is not None:
            _, requested_dtype = normalize_output_dtype(output_dtype)
            if out.dtype != requested_dtype:
                raise ValueError("output_dtype disagrees with caller-owned out")
        dtype_name, resolved_dtype = normalize_output_dtype(out.dtype)
        if out.device != x.device:
            raise ValueError(
                f"out device {out.device} differs from x device {x.device}"
            )
        expected_shape = (x.shape[0], weight.out_features)
        if tuple(out.shape) != expected_shape:
            raise ValueError(
                f"out shape must be {expected_shape}, got {tuple(out.shape)}"
            )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        if out.is_neg():
            raise ValueError("out must not be a lazy negative view")
        if out.numel() > 0 and out.data_ptr() % 16 != 0:
            raise ValueError("out must be 16-byte aligned")
        _check_output_disjoint(
            out,
            (
                ("x", x),
                ("packed_dense", weight.packed_dense),
                ("csr_row_ptr", weight.csr_row_ptr),
                ("csr_col_val", weight.csr_col_val),
            ),
        )
        _check_autograd_contract(x, out)
    else:
        dtype_name, resolved_dtype = normalize_output_dtype(output_dtype)
        _check_autograd_contract(x)

    stream_int = _resolve_validated_stream_int(x.device, cuda_stream, cuda_driver=cuda)
    weight._ensure_validated_for_execution(
        _stream_int=stream_int,
        _explicit_stream=cuda_stream is not None,
    )
    return resolved_dtype, dtype_name, stream_int


def validate_gemv_inputs(
    x: torch.Tensor,
    weight: BF12CSRWeight,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    *,
    cuda_stream: object | None = None,
) -> tuple[torch.dtype, str]:
    """Validate operand devices, dtypes, shapes, contiguity, alignment, and aliasing."""
    resolved_dtype, dtype_name, _ = _validate_gemv_inputs_with_stream(
        x,
        weight,
        out=out,
        output_dtype=output_dtype,
        cuda_stream=cuda_stream,
    )
    return resolved_dtype, dtype_name


class BF12CSRGemvKernel:
    """Bit-exact lossless BF12 + CSR Tensor-Core GEMV kernel.

    - ``warps_per_n`` warps split ``K`` per 16-row ``N``-tile (``warps_per_n == 1``
      skips shared-memory reduction).
    - ``n_groups`` 16-row ``N``-tiles per CTA share L1 activation loads across warps.
    - All ``warps_per_n`` warps in each tile group stride across CSR outlier lists
      in FP32 before a bank-conflict-free one-stage (``warps_per_n <= 4``) or
      two-stage (``warps_per_n > 4``) shared-memory reduction.
    - When ``const_lut`` is provided, the 16-byte exponent LUT is folded into
      immediate ``prmt.b32`` operands; when ``const_lut`` is ``None``, the LUT is
      read from four runtime ``Uint32`` kernel arguments.
    """

    def __init__(
        self,
        n: int,
        k: int,
        max_rows: int,
        warps_per_n: int = 24,
        n_groups: int = 1,
        smem_m_tiles: int = 4,
        const_lut: tuple[int, int, int, int] | None = None,
    ):
        n, k = validate_weight_geometry(n, k)
        max_rows = _require_exact_int("max_rows", max_rows)
        if max_rows <= 0 or max_rows > MAX_SINGLE_LAUNCH_M:
            raise ValueError(
                f"max_rows must be in [1, {MAX_SINGLE_LAUNCH_M}], got {max_rows}"
            )
        warps_per_n, n_groups, smem_m_tiles = validate_schedule(
            (warps_per_n, n_groups, smem_m_tiles)
        )
        self.n = n
        self.k = k
        self.max_rows = max_rows
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.chunks = self.k // BF12_CHUNK_K
        self.warps_per_n = min(warps_per_n, self.chunks)
        self.n_groups = n_groups
        self.total_warps = self.warps_per_n * self.n_groups
        self.smem_m_tiles = (
            1 if self.warps_per_n == 1 else min(smem_m_tiles, self.max_m_tiles)
        )
        smem_bytes = schedule_smem_bytes(
            self.max_rows, self.k, self.warps_per_n, self.n_groups, self.smem_m_tiles
        )
        if smem_bytes > BF12_MAX_STATIC_SMEM_BYTES:
            raise ValueError(
                f"schedule {(warps_per_n, n_groups, smem_m_tiles)!r} requires "
                f"{smem_bytes} bytes of static SMEM, exceeding {BF12_MAX_STATIC_SMEM_BYTES}"
            )
        if const_lut is None:
            self.const_lut = None
        else:
            if isinstance(const_lut, (str, bytes, bytearray)) or len(const_lut) != 4:
                raise ValueError("const_lut must be a 4-tuple of uint32 words")
            self.const_lut = tuple(
                _validate_lut_word(f"const_lut[{idx}]", word)
                for idx, word in enumerate(const_lut)
            )
            _validate_lut_outlier_slot("const_lut[3]", self.const_lut[3])

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        sz = (
            max(1, self.n_groups * self.warps_per_n * 32 * 4 * self.smem_m_tiles)
            if self.warps_per_n > 1
            else 1
        )
        annotations: dict[str, object] = {
            "partials": cute.struct.Align[cute.struct.MemRange[Float32, sz], 16],
        }
        if self.warps_per_n > 1 and stage1_reduction_groups(self.warps_per_n) > 1:
            rp_sz = self.n_groups * BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP
            annotations["row_ptrs"] = cute.struct.Align[
                cute.struct.MemRange[Int32, rp_sz], 16
            ]
        SharedStorage.__annotations__ = annotations
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        packed: cute.Pointer,
        csr_row_ptr: cute.Pointer,
        csr_col_val: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        csr_nnz: Int32,
        x_stride: Int64,
        output_stride: Int64,
        lut0: Uint32,
        lut1: Uint32,
        lut2: Uint32,
        lut3: Uint32,
        stream: cuda.CUstream,
    ):
        grid_x = ((self.n // BF12_TILE_N) + self.n_groups - 1) // self.n_groups
        self.kernel(
            _flat(x),
            _flat(packed),
            _flat(csr_row_ptr),
            _flat(csr_col_val),
            _flat(output),
            rows,
            csr_nnz,
            x_stride,
            output_stride,
            lut0,
            lut1,
            lut2,
            lut3,
        ).launch(
            grid=(grid_x, 1, 1), block=(self.total_warps * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        packed: cute.Tensor,
        csr_row_ptr: cute.Tensor,
        csr_col_val: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        csr_nnz: Int32,
        x_stride: Int64,
        output_stride: Int64,
        lut0: Uint32,
        lut1: Uint32,
        lut2: Uint32,
        lut3: Uint32,
    ):
        result_dtype = output.element_type
        thread, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()

        warp_global = Int32(thread) >> Int32(5)
        lane = Int32(thread) & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        if cutlass.const_expr(self.n_groups == 1):
            ng = Int32(0)
            warp = warp_global
        else:
            ng = warp_global // Int32(self.warps_per_n)
            warp = warp_global % Int32(self.warps_per_n)

        n_tile_raw = Int32(bx) * Int32(self.n_groups) + ng
        valid_tile = n_tile_raw < Int32(self.n // BF12_TILE_N)
        n_tile = cutlass.min(n_tile_raw, Int32(self.n // BF12_TILE_N - 1))
        first = n_tile * Int32(BF12_TILE_N)

        x_base = get_ptr_as_int64(source, Int64(0))
        w_base = (
            get_ptr_as_int64(packed, Int64(0))
            + Int64(n_tile) * Int64(self.chunks * BF12_CHUNK_BYTES)
            + Int64(lane * 32)
        )
        row_ptr_base = get_ptr_as_int64(csr_row_ptr, Int64(0))
        col_val_base = get_ptr_as_int64(csr_col_val, Int64(0))
        x_stride_bytes = x_stride * Int64(2)

        if cutlass.const_expr(self.const_lut is not None):
            k_lut0 = Uint32(self.const_lut[0])
            k_lut1 = Uint32(self.const_lut[1])
            k_lut2 = Uint32(self.const_lut[2])
            k_lut3 = Uint32(self.const_lut[3])
        else:
            k_lut0, k_lut1, k_lut2, k_lut3 = lut0, lut1, lut2, lut3

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        chunk = warp
        while chunk < Int32(self.chunks):
            cbase = w_base + Int64(chunk) * Int64(BF12_CHUNK_BYTES)
            sm_lo = ld_global_nc_noalloc_evict_first_v8_b32(cbase)
            sm_hi = ld_global_nc_noalloc_evict_first_v8_b32(cbase + Int64(1024))
            exp_lh = ld_global_nc_noalloc_evict_first_v8_b32(cbase + Int64(2048))
            k_chunk_bytes = Int64(chunk) * Int64(256) + Int64(quad * 64)

            for j in cutlass.range_constexpr(4):
                el, eh = exp_lh[j], exp_lh[j + 4]
                al0, al1 = _decode_bf12x4_lut(
                    sm_lo[2 * j], el & Uint32(0xFFFF), k_lut0, k_lut1, k_lut2, k_lut3
                )
                al2, al3 = _decode_bf12x4_lut(
                    sm_lo[2 * j + 1], el >> Uint32(16), k_lut0, k_lut1, k_lut2, k_lut3
                )
                ah0, ah1 = _decode_bf12x4_lut(
                    sm_hi[2 * j], eh & Uint32(0xFFFF), k_lut0, k_lut1, k_lut2, k_lut3
                )
                ah2, ah3 = _decode_bf12x4_lut(
                    sm_hi[2 * j + 1], eh >> Uint32(16), k_lut0, k_lut1, k_lut2, k_lut3
                )

                x_off_bytes = k_chunk_bytes + Int64(j * 16)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    row_x = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                    b0, b1, b2, b3 = ld_global_nc_v4_u32(
                        x_base + Int64(row_x) * x_stride_bytes + x_off_bytes
                    )
                    d0, d1, d2, d3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, al0, ah0, al1, ah1, b0, b1
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, al2, ah2, al3, ah3, b2, b3
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = d0, d1, d2, d3
            chunk += Int32(self.warps_per_n)

        # CSR outlier accumulation and epilogue writeback / SMEM reduction.
        # - warps_per_n <= 4 (direct writeback or 1-stage SMEM): all warps_per_n
        #   warps stride directly over csr_row_ptr/csr_col_val once before reduction.
        # - warps_per_n > 4 (2-stage SMEM): warp 0 lanes 0..16 load the 17 row_ptr
        #   boundaries per N-tile once into SMEM before Sync 1 (eliminating redundant
        #   global row_ptr loads across up to 32 warps); Stage-1 warps 0..G-1 then
        #   stride CSR outliers in parallel using the SMEM-cached boundaries.
        f_lo = first + group
        f_hi = first + group + Int32(8)
        stage1_groups = stage1_reduction_groups(self.warps_per_n)

        if cutlass.const_expr(stage1_groups == 1):
            if valid_tile and csr_nnz > Int32(0) and quad * Int32(2) < rows:
                s_lo = cutlass.max(
                    Int32(0),
                    cutlass.min(
                        _ld_global_nc_i32(row_ptr_base + Int64(f_lo) * Int64(4)),
                        csr_nnz,
                    ),
                )
                e_lo = cutlass.max(
                    s_lo,
                    cutlass.min(
                        _ld_global_nc_i32(
                            row_ptr_base + Int64(f_lo + Int32(1)) * Int64(4)
                        ),
                        csr_nnz,
                    ),
                )
                if s_lo < e_lo:
                    idx = Int64(s_lo) + Int64(warp)
                    end_lo = Int64(e_lo)
                    while idx < end_lo:
                        entry = ld_global_nc_u32(col_val_base + idx * Int64(4))
                        col = Int64(entry & Uint32(0xFFFF))
                        if col < Int64(self.k):
                            val = _u32_high_bf16_to_f32(entry)
                            for mt in cutlass.range_constexpr(self.max_m_tiles):
                                r0 = Int32(mt * 8) + quad * Int32(2)
                                r1 = r0 + Int32(1)
                                if r0 < rows:
                                    acc[mt, 0] = acc[
                                        mt, 0
                                    ] + val * _ld_global_nc_bf16_as_f32(
                                        x_base
                                        + Int64(r0) * x_stride_bytes
                                        + col * Int64(2)
                                    )
                                if r1 < rows:
                                    acc[mt, 1] = acc[
                                        mt, 1
                                    ] + val * _ld_global_nc_bf16_as_f32(
                                        x_base
                                        + Int64(r1) * x_stride_bytes
                                        + col * Int64(2)
                                    )
                        idx += Int64(self.warps_per_n)

                s_hi = cutlass.max(
                    Int32(0),
                    cutlass.min(
                        _ld_global_nc_i32(row_ptr_base + Int64(f_hi) * Int64(4)),
                        csr_nnz,
                    ),
                )
                e_hi = cutlass.max(
                    s_hi,
                    cutlass.min(
                        _ld_global_nc_i32(
                            row_ptr_base + Int64(f_hi + Int32(1)) * Int64(4)
                        ),
                        csr_nnz,
                    ),
                )
                if s_hi < e_hi:
                    idx2 = Int64(s_hi) + Int64(warp)
                    end_hi = Int64(e_hi)
                    while idx2 < end_hi:
                        entry = ld_global_nc_u32(col_val_base + idx2 * Int64(4))
                        col = Int64(entry & Uint32(0xFFFF))
                        if col < Int64(self.k):
                            val = _u32_high_bf16_to_f32(entry)
                            for mt in cutlass.range_constexpr(self.max_m_tiles):
                                r0 = Int32(mt * 8) + quad * Int32(2)
                                r1 = r0 + Int32(1)
                                if r0 < rows:
                                    acc[mt, 2] = acc[
                                        mt, 2
                                    ] + val * _ld_global_nc_bf16_as_f32(
                                        x_base
                                        + Int64(r0) * x_stride_bytes
                                        + col * Int64(2)
                                    )
                                if r1 < rows:
                                    acc[mt, 3] = acc[
                                        mt, 3
                                    ] + val * _ld_global_nc_bf16_as_f32(
                                        x_base
                                        + Int64(r1) * x_stride_bytes
                                        + col * Int64(2)
                                    )
                        idx2 += Int64(self.warps_per_n)

        if cutlass.const_expr(self.warps_per_n == 1):
            if valid_tile:
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    r0 = Int32(mt * 8) + quad * Int32(2)
                    r1 = r0 + Int32(1)
                    if r0 < rows:
                        output[Int64(r0) * output_stride + Int64(f_lo)] = acc[mt, 0].to(
                            result_dtype
                        )
                        output[Int64(r0) * output_stride + Int64(f_hi)] = acc[mt, 2].to(
                            result_dtype
                        )
                    if r1 < rows:
                        output[Int64(r1) * output_stride + Int64(f_lo)] = acc[mt, 1].to(
                            result_dtype
                        )
                        output[Int64(r1) * output_stride + Int64(f_hi)] = acc[mt, 3].to(
                            result_dtype
                        )
        else:
            storage = cutlass.memory.SmemAllocator().allocate(
                self._shared_storage_cls()
            )
            partials = storage.partials.get_tensor(
                cute.make_layout(
                    (self.n_groups * self.warps_per_n * 32 * 4 * self.smem_m_tiles,)
                )
            )
            # SoA layout across (ng, lm, warp, e, lane) keeps lane l on bank l
            # (zero SMEM bank conflicts across all 32 lanes).
            lm_stride = self.warps_per_n * 128
            ng_stride = self.smem_m_tiles * lm_stride
            num_passes = (self.max_m_tiles + self.smem_m_tiles - 1) // self.smem_m_tiles

            if cutlass.const_expr(stage1_groups > 1):
                row_ptrs = storage.row_ptrs.get_tensor(
                    cute.make_layout(
                        (self.n_groups * BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP,)
                    )
                )
                if (
                    warp == Int32(0)
                    and lane < Int32(BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP)
                    and valid_tile
                    and csr_nnz > Int32(0)
                ):
                    row_ptrs[ng * Int32(BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP) + lane] = (
                        cutlass.max(
                            Int32(0),
                            cutlass.min(
                                _ld_global_nc_i32(
                                    row_ptr_base + Int64(first + lane) * Int64(4)
                                ),
                                csr_nnz,
                            ),
                        )
                    )

            for p_idx in cutlass.range_constexpr(num_passes):
                mt_start = p_idx * self.smem_m_tiles
                if cutlass.const_expr(stage1_groups == 1):
                    # Single-stage reduction for warps_per_n <= 4 (1 barrier).
                    for lm in cutlass.range_constexpr(self.smem_m_tiles):
                        mt = mt_start + lm
                        if cutlass.const_expr(mt < self.max_m_tiles):
                            owner = lm % self.warps_per_n
                            if warp != Int32(owner):
                                base = (
                                    ng * Int32(ng_stride)
                                    + Int32(lm * lm_stride)
                                    + warp * Int32(128)
                                    + lane
                                )
                                for e in cutlass.range_constexpr(4):
                                    partials[base + Int32(e * 32)] = acc[mt, e]
                    cute.arch.sync_threads()

                    for lm in cutlass.range_constexpr(self.smem_m_tiles):
                        mt = mt_start + lm
                        if cutlass.const_expr(mt < self.max_m_tiles):
                            owner = lm % self.warps_per_n
                            if warp == Int32(owner) and valid_tile:
                                t0 = acc[mt, 0]
                                t1 = acc[mt, 1]
                                t2 = acc[mt, 2]
                                t3 = acc[mt, 3]
                                for sw in cutlass.range_constexpr(self.warps_per_n):
                                    if cutlass.const_expr(sw != owner):
                                        pbase = (
                                            ng * Int32(ng_stride)
                                            + Int32(lm * lm_stride + sw * 128)
                                            + lane
                                        )
                                        t0 = t0 + partials[pbase + Int32(0)]
                                        t1 = t1 + partials[pbase + Int32(32)]
                                        t2 = t2 + partials[pbase + Int32(64)]
                                        t3 = t3 + partials[pbase + Int32(96)]
                                r0 = Int32(mt * 8) + quad * Int32(2)
                                r1 = r0 + Int32(1)
                                if r0 < rows:
                                    output[Int64(r0) * output_stride + Int64(f_lo)] = (
                                        t0.to(result_dtype)
                                    )
                                    output[Int64(r0) * output_stride + Int64(f_hi)] = (
                                        t2.to(result_dtype)
                                    )
                                if r1 < rows:
                                    output[Int64(r1) * output_stride + Int64(f_lo)] = (
                                        t1.to(result_dtype)
                                    )
                                    output[Int64(r1) * output_stride + Int64(f_hi)] = (
                                        t3.to(result_dtype)
                                    )
                else:
                    # Two-stage parallel reduction for warps_per_n > 4 (2 barriers):
                    # Stage 1 folds warp slots [stage1_groups, warps_per_n) and
                    # Stage-1-distributed CSR outliers into warps [0, stage1_groups);
                    # Stage 2 folds [0, stage1_groups) into owner.
                    # Stage 1 reads only partials slots >= stage1_groups and writes
                    # only slots < stage1_groups, so no intermediate WAR barrier is needed.
                    if warp >= Int32(stage1_groups):
                        for lm in cutlass.range_constexpr(self.smem_m_tiles):
                            mt = mt_start + lm
                            if cutlass.const_expr(mt < self.max_m_tiles):
                                base = (
                                    ng * Int32(ng_stride)
                                    + Int32(lm * lm_stride)
                                    + warp * Int32(128)
                                    + lane
                                )
                                for e in cutlass.range_constexpr(4):
                                    partials[base + Int32(e * 32)] = acc[mt, e]
                    cute.arch.sync_threads()

                    max_steps = (self.warps_per_n - 1) // stage1_groups
                    if warp < Int32(stage1_groups):
                        if (
                            valid_tile
                            and csr_nnz > Int32(0)
                            and Int32(mt_start * 8) + quad * Int32(2) < rows
                        ):
                            rp_base = ng * Int32(BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP)
                            s_lo = row_ptrs[rp_base + group]
                            e_lo = cutlass.max(
                                s_lo, row_ptrs[rp_base + group + Int32(1)]
                            )
                            if s_lo < e_lo:
                                idx = Int64(s_lo) + Int64(warp)
                                end_lo = Int64(e_lo)
                                while idx < end_lo:
                                    entry = ld_global_nc_u32(
                                        col_val_base + idx * Int64(4)
                                    )
                                    col = Int64(entry & Uint32(0xFFFF))
                                    if col < Int64(self.k):
                                        val = _u32_high_bf16_to_f32(entry)
                                        for lm in cutlass.range_constexpr(
                                            self.smem_m_tiles
                                        ):
                                            mt = mt_start + lm
                                            if cutlass.const_expr(
                                                mt < self.max_m_tiles
                                            ):
                                                r0 = Int32(mt * 8) + quad * Int32(2)
                                                r1 = r0 + Int32(1)
                                                if r0 < rows:
                                                    acc[mt, 0] = acc[
                                                        mt, 0
                                                    ] + val * _ld_global_nc_bf16_as_f32(
                                                        x_base
                                                        + Int64(r0) * x_stride_bytes
                                                        + col * Int64(2)
                                                    )
                                                if r1 < rows:
                                                    acc[mt, 1] = acc[
                                                        mt, 1
                                                    ] + val * _ld_global_nc_bf16_as_f32(
                                                        x_base
                                                        + Int64(r1) * x_stride_bytes
                                                        + col * Int64(2)
                                                    )
                                    idx += Int64(stage1_groups)

                            s_hi = row_ptrs[rp_base + group + Int32(8)]
                            e_hi = cutlass.max(
                                s_hi, row_ptrs[rp_base + group + Int32(9)]
                            )
                            if s_hi < e_hi:
                                idx2 = Int64(s_hi) + Int64(warp)
                                end_hi = Int64(e_hi)
                                while idx2 < end_hi:
                                    entry = ld_global_nc_u32(
                                        col_val_base + idx2 * Int64(4)
                                    )
                                    col = Int64(entry & Uint32(0xFFFF))
                                    if col < Int64(self.k):
                                        val = _u32_high_bf16_to_f32(entry)
                                        for lm in cutlass.range_constexpr(
                                            self.smem_m_tiles
                                        ):
                                            mt = mt_start + lm
                                            if cutlass.const_expr(
                                                mt < self.max_m_tiles
                                            ):
                                                r0 = Int32(mt * 8) + quad * Int32(2)
                                                r1 = r0 + Int32(1)
                                                if r0 < rows:
                                                    acc[mt, 2] = acc[
                                                        mt, 2
                                                    ] + val * _ld_global_nc_bf16_as_f32(
                                                        x_base
                                                        + Int64(r0) * x_stride_bytes
                                                        + col * Int64(2)
                                                    )
                                                if r1 < rows:
                                                    acc[mt, 3] = acc[
                                                        mt, 3
                                                    ] + val * _ld_global_nc_bf16_as_f32(
                                                        x_base
                                                        + Int64(r1) * x_stride_bytes
                                                        + col * Int64(2)
                                                    )
                                    idx2 += Int64(stage1_groups)

                        for lm in cutlass.range_constexpr(self.smem_m_tiles):
                            mt = mt_start + lm
                            if cutlass.const_expr(mt < self.max_m_tiles):
                                s0 = acc[mt, 0]
                                s1 = acc[mt, 1]
                                s2 = acc[mt, 2]
                                s3 = acc[mt, 3]
                                for step in cutlass.range_constexpr(1, max_steps + 1):
                                    src_w = warp + Int32(step * stage1_groups)
                                    if cutlass.const_expr(
                                        step < max_steps
                                        or self.warps_per_n % stage1_groups == 0
                                    ):
                                        pbase = (
                                            ng * Int32(ng_stride)
                                            + Int32(lm * lm_stride)
                                            + src_w * Int32(128)
                                            + lane
                                        )
                                        s0 = s0 + partials[pbase + Int32(0)]
                                        s1 = s1 + partials[pbase + Int32(32)]
                                        s2 = s2 + partials[pbase + Int32(64)]
                                        s3 = s3 + partials[pbase + Int32(96)]
                                    else:
                                        if src_w < Int32(self.warps_per_n):
                                            pbase = (
                                                ng * Int32(ng_stride)
                                                + Int32(lm * lm_stride)
                                                + src_w * Int32(128)
                                                + lane
                                            )
                                            s0 = s0 + partials[pbase + Int32(0)]
                                            s1 = s1 + partials[pbase + Int32(32)]
                                            s2 = s2 + partials[pbase + Int32(64)]
                                            s3 = s3 + partials[pbase + Int32(96)]
                                owner = lm % stage1_groups
                                if warp == Int32(owner):
                                    acc[mt, 0] = s0
                                    acc[mt, 1] = s1
                                    acc[mt, 2] = s2
                                    acc[mt, 3] = s3
                                else:
                                    wbase = (
                                        ng * Int32(ng_stride)
                                        + Int32(lm * lm_stride)
                                        + warp * Int32(128)
                                        + lane
                                    )
                                    partials[wbase + Int32(0)] = s0
                                    partials[wbase + Int32(32)] = s1
                                    partials[wbase + Int32(64)] = s2
                                    partials[wbase + Int32(96)] = s3
                    cute.arch.sync_threads()

                    for lm in cutlass.range_constexpr(self.smem_m_tiles):
                        mt = mt_start + lm
                        if cutlass.const_expr(mt < self.max_m_tiles):
                            owner = lm % stage1_groups
                            if warp == Int32(owner) and valid_tile:
                                t0 = acc[mt, 0]
                                t1 = acc[mt, 1]
                                t2 = acc[mt, 2]
                                t3 = acc[mt, 3]
                                for sw in cutlass.range_constexpr(stage1_groups):
                                    if cutlass.const_expr(sw != owner):
                                        pbase = (
                                            ng * Int32(ng_stride)
                                            + Int32(lm * lm_stride + sw * 128)
                                            + lane
                                        )
                                        t0 = t0 + partials[pbase + Int32(0)]
                                        t1 = t1 + partials[pbase + Int32(32)]
                                        t2 = t2 + partials[pbase + Int32(64)]
                                        t3 = t3 + partials[pbase + Int32(96)]
                                r0 = Int32(mt * 8) + quad * Int32(2)
                                r1 = r0 + Int32(1)
                                if r0 < rows:
                                    output[Int64(r0) * output_stride + Int64(f_lo)] = (
                                        t0.to(result_dtype)
                                    )
                                    output[Int64(r0) * output_stride + Int64(f_hi)] = (
                                        t2.to(result_dtype)
                                    )
                                if r1 < rows:
                                    output[Int64(r1) * output_stride + Int64(f_lo)] = (
                                        t1.to(result_dtype)
                                    )
                                    output[Int64(r1) * output_stride + Int64(f_hi)] = (
                                        t3.to(result_dtype)
                                    )

                if cutlass.const_expr(p_idx + 1 < num_passes):
                    cute.arch.sync_threads()


def _resolve_stream(
    cuda_stream: object | None,
    ordinal: int,
) -> cuda.CUstream:
    if cuda_stream is None:
        stream_obj = torch.cuda.current_stream(torch.device("cuda", ordinal))
        raw_int = _normalize_and_validate_cuda_stream(
            stream_obj, ordinal, cuda_driver=cuda
        )
        return cuda.CUstream(raw_int)
    raw_int = _normalize_and_validate_cuda_stream(
        cuda_stream, ordinal, cuda_driver=cuda
    )
    return (
        cuda_stream
        if isinstance(cuda_stream, cuda.CUstream)
        else cuda.CUstream(raw_int)
    )


@program_cache
def _compile_bf12_csr_gemv_cached(
    ordinal: int,
    n: int,
    k: int,
    max_m_tiles: int,
    output_dtype: str,
    warps_per_n: int,
    n_groups: int,
    smem_m_tiles: int,
    const_lut: tuple[int, int, int, int] | None,
):
    out_torch_dtype, out_ctype, out_elem_size = _SUPPORTED_OUTPUT_DTYPES[output_dtype]
    chunk_cap = int(max_m_tiles) * 8
    target_device = torch.device("cuda", ordinal)

    fake_x = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_packed = make_ptr(Uint8, 32, cute.AddressSpace.gmem, assumed_align=32)
    fake_row_ptr = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    fake_col_val = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    fake_out = make_ptr(out_ctype, 16, cute.AddressSpace.gmem, assumed_align=16)

    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            BF12CSRGemvKernel(
                n=n,
                k=k,
                max_rows=chunk_cap,
                warps_per_n=warps_per_n,
                n_groups=n_groups,
                smem_m_tiles=smem_m_tiles,
                const_lut=const_lut,
            ),
            fake_x,
            fake_packed,
            fake_row_ptr,
            fake_col_val,
            fake_out,
            Int32(1),
            Int32(0),
            Int64(k),
            Int64(n),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            cuda.CUstream(0),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.bf12_csr_gemv",
                4,
                (
                    int(n),
                    int(k),
                    int(max_m_tiles),
                    output_dtype,
                    int(warps_per_n),
                    int(n_groups),
                    int(smem_m_tiles),
                    const_lut,
                ),
            ),
        )

    def _run_unchecked(
        x: torch.Tensor,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        out: torch.Tensor,
        lut0: int,
        lut1: int,
        lut2: int,
        lut3: int,
        *,
        cuda_stream: object | None = None,
        _stream_int: int | None = None,
        bump_version: bool = False,
    ) -> torch.Tensor:
        rows = int(x.shape[0])
        if rows == 0:
            return out
        x_stride = int(x.stride(0))
        out_stride = int(out.stride(0))
        x_base_ptr = int(x.data_ptr())
        out_base_ptr = int(out.data_ptr())
        packed_ptr = make_ptr(
            Uint8, packed_dense.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )
        row_ptr = make_ptr(
            Int32, csr_row_ptr.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        )
        col_val_ptr = make_ptr(
            Uint32, csr_col_val.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        )
        u_lut0 = Uint32(lut0)
        u_lut1 = Uint32(lut1)
        u_lut2 = Uint32(lut2)
        u_lut3 = Uint32(lut3)
        i_x_stride = Int64(x_stride)
        i_out_stride = Int64(out_stride)

        with torch.cuda.device(ordinal):
            cu_stream = (
                cuda.CUstream(_stream_int)
                if _stream_int is not None
                else _resolve_stream(cuda_stream, ordinal)
            )
            if rows <= chunk_cap:
                run_compiled(
                    raw,
                    (
                        make_ptr(
                            BFloat16,
                            x_base_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        packed_ptr,
                        row_ptr,
                        col_val_ptr,
                        make_ptr(
                            out_ctype,
                            out_base_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        Int32(rows),
                        Int32(int(csr_col_val.numel())),
                        i_x_stride,
                        i_out_stride,
                        u_lut0,
                        u_lut1,
                        u_lut2,
                        u_lut3,
                        cu_stream,
                    ),
                )
            else:
                x_row_bytes = x_stride * 2
                out_row_bytes = out_stride * out_elem_size
                i_nnz = Int32(int(csr_col_val.numel()))
                offset = 0
                while offset < rows:
                    chunk_rows = min(chunk_cap, rows - offset)
                    run_compiled(
                        raw,
                        (
                            make_ptr(
                                BFloat16,
                                x_base_ptr + offset * x_row_bytes,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            packed_ptr,
                            row_ptr,
                            col_val_ptr,
                            make_ptr(
                                out_ctype,
                                out_base_ptr + offset * out_row_bytes,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            Int32(chunk_rows),
                            i_nnz,
                            i_x_stride,
                            i_out_stride,
                            u_lut0,
                            u_lut1,
                            u_lut2,
                            u_lut3,
                            cu_stream,
                        ),
                    )
                    offset += chunk_rows
        if bump_version:
            torch.autograd.graph.increment_version(out)
        return out

    def run(
        x: torch.Tensor,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        out: torch.Tensor,
        lut0: int,
        lut1: int,
        lut2: int,
        lut3: int,
        *,
        cuda_stream: object | None = None,
    ) -> torch.Tensor:
        if out is None:
            raise TypeError("out must be a torch.Tensor")
        luts, stream_int = _validate_raw_operands(
            x,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            out,
            lut0,
            lut1,
            lut2,
            lut3,
            expected_n=n,
            expected_k=k,
            expected_output_dtype=out_torch_dtype,
            expected_device=target_device,
            expected_lut_u32=const_lut,
            cuda_stream=cuda_stream,
        )
        return _run_unchecked(
            x,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            out,
            luts[0],
            luts[1],
            luts[2],
            luts[3],
            _stream_int=stream_int,
            bump_version=True,
        )

    run._run_unchecked = _run_unchecked
    return attach_programs(run, raw)


def compile_bf12_csr_gemv(
    out_features: int,
    in_features: int,
    max_rows: int,
    output_dtype: torch.dtype | str = torch.bfloat16,
    *,
    exp_lut: tuple[int, ...] | None = None,
    schedule: tuple[int, int, int] | None = None,
    device: torch.device | int | str | None = None,
):
    """Compile (or fetch from program cache) a BF12 + CSR GEMV launcher.

    When ``exp_lut`` is supplied, the 16-byte exponent table is specialized as
    compile-time immediate operands in PTX ``prmt.b32`` instructions for peak
    throughput.  When ``exp_lut`` is ``None``, a single LUT-agnostic binary is
    compiled that reads the table from runtime kernel arguments.

    Callers must pass finite activations ``x``; dense MMA multiplies outlier
    slots by ``0.0`` before the CSR outlier pass adds the exact outlier terms,
    so non-finite activations at CSR outlier coordinates can produce ``NaN``.
    """
    n, k = validate_weight_geometry(out_features, in_features)
    rows = _require_exact_int("max_rows", max_rows)
    if not 0 < rows < (1 << 31):
        raise ValueError(f"max_rows must be positive and fit Int32, got {rows}")
    dtype_name, _ = normalize_output_dtype(output_dtype)
    const_lut = None if exp_lut is None else pack_exp_lut_u32(exp_lut)
    capped_rows = min(rows, MAX_SINGLE_LAUNCH_M)
    max_m_tiles = (capped_rows + 7) // 8
    warps_per_n, n_groups, smem_m_tiles = (
        select_schedule(capped_rows)
        if schedule is None
        else validate_schedule(schedule)
    )
    eff_wpn, eff_ng, eff_smt = effective_schedule(
        capped_rows, k, warps_per_n, n_groups, smem_m_tiles
    )
    smem_bytes = schedule_smem_bytes(capped_rows, k, eff_wpn, eff_ng, eff_smt)
    if smem_bytes > BF12_MAX_STATIC_SMEM_BYTES:
        raise ValueError(
            f"schedule {(warps_per_n, n_groups, smem_m_tiles)!r} requires "
            f"{smem_bytes} bytes of static SMEM, exceeding {BF12_MAX_STATIC_SMEM_BYTES}"
        )
    if device is None:
        ordinal = _validate_cuda_ordinal(torch.cuda.current_device(), name="device")
    elif isinstance(device, bool):
        raise TypeError("device must be a CUDA device, int ordinal, str, or None")
    elif isinstance(device, int):
        ordinal = _validate_cuda_ordinal(device, name="device")
    elif isinstance(device, str):
        parsed = _parse_cuda_device_string_ordinal(device, name="device")
        raw_ordinal = torch.cuda.current_device() if parsed is None else parsed
        ordinal = _validate_cuda_ordinal(raw_ordinal, name="device")
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"device must be a CUDA device, got {dev}")
        raw_ordinal = torch.cuda.current_device() if dev.index is None else dev.index
        ordinal = _validate_cuda_ordinal(raw_ordinal, name="device")
    return _compile_bf12_csr_gemv_cached(
        ordinal,
        n,
        k,
        max_m_tiles,
        dtype_name,
        eff_wpn,
        eff_ng,
        eff_smt,
        const_lut,
    )


compile_bf12_csr_gemv.cache_clear = _compile_bf12_csr_gemv_cached.cache_clear
compile_bf12_csr_gemv.cache_info = _compile_bf12_csr_gemv_cached.cache_info

__all__ = [
    "BF12CSRGemvKernel",
    "MAX_SINGLE_LAUNCH_M",
    "compile_bf12_csr_gemv",
    "normalize_output_dtype",
    "select_schedule",
    "validate_gemv_inputs",
    "validate_schedule",
]
