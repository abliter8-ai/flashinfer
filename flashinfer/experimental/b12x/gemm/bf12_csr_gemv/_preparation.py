"""Prepared plan, binding, and custom-op wrappers for BF12 + CSR GEMV."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import threading

import torch
from torch._higher_order_ops.effects import EffectType, _register_effectful_op
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ._kernel import (
    _check_autograd_contract,
    _check_no_neg_views,
    _validate_cuda_ordinal,
    _validate_lut_outlier_slot,
    _validate_lut_word,
    _validate_raw_operands,
    compile_bf12_csr_gemv,
    normalize_output_dtype,
)
from ._tuning import BF12CSRGemvConfig, BF12CSRGemvQuery, TUNING
from ._weight import (
    BF12_CHUNK_BYTES,
    BF12_CHUNK_K,
    BF12_MAX_K,
    BF12_MAX_N,
    BF12_TILE_N,
    BF12CSRWeight,
    _MAX_INT32,
    _is_contiguous_symbolic,
    _stream_context_from_int,
    pack_exp_lut_u32,
)


def query_from_call(
    x: torch.Tensor,
    weight: BF12CSRWeight,
    *,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    specialize_lut: bool = True,
) -> BF12CSRGemvQuery:
    """Capture geometry and output dtype without performing GPU work."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")
    if not isinstance(specialize_lut, bool):
        raise TypeError("specialize_lut must be a bool")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must have dtype bfloat16, got {x.dtype}")
    if x.ndim != 2 or x.shape[1] != weight.in_features:
        raise ValueError("BF12 + CSR GEMV requires x[M, K] matching weight.in_features")
    if weight.device != x.device:
        raise ValueError("x and weight must share a device")
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch.Tensor")
        if out.device != x.device:
            raise ValueError("out and x must share a device")
        if out.ndim != 2 or tuple(out.shape) != (x.shape[0], weight.out_features):
            raise ValueError(
                f"out shape must be {(x.shape[0], weight.out_features)}, "
                f"got {tuple(out.shape)}"
            )
        if output_dtype is not None:
            _, req_dtype = normalize_output_dtype(output_dtype)
            if out.dtype != req_dtype:
                raise ValueError("output_dtype disagrees with caller-owned out")
        dtype_name, _ = normalize_output_dtype(out.dtype)
    else:
        dtype_name, _ = normalize_output_dtype(output_dtype)
    query = BF12CSRGemvQuery(
        max_rows=max(1, int(x.shape[0])),
        in_features=weight.in_features,
        out_features=weight.out_features,
        output_dtype=dtype_name,
        exp_lut=weight.exp_lut if specialize_lut else None,
    )
    TUNING.validate_query(query, None)
    return query


@program_cache(scope="preparation")
def compile_gemv(query_payload, config_payload, ordinal):
    """Compile the selected BF12 + CSR GEMV schedule and retain its launcher."""
    ordinal = _validate_cuda_ordinal(ordinal, name="ordinal")
    query = BF12CSRGemvQuery(**dict(query_payload))
    config = BF12CSRGemvConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    launcher = compile_bf12_csr_gemv(
        query.out_features,
        query.in_features,
        query.max_rows,
        query.output_dtype,
        exp_lut=query.exp_lut,
        schedule=(config.warps_per_n, config.n_groups, config.smem_m_tiles),
        device=ordinal,
    )
    return {"gemv": launcher}


@dataclass(frozen=True)
class _BF12CSRGemvCallBinding:
    """Per-call binding holding optional fixed operands for zero-overhead replay."""

    state: "_BF12CSRGemvExecutionState"
    x: torch.Tensor | None = None
    weight: BF12CSRWeight | None = None
    out: torch.Tensor | None = None

    def run(
        self,
        x: torch.Tensor | None = None,
        weight: BF12CSRWeight | None = None,
        *,
        out: torch.Tensor | None = None,
        cuda_stream: object | None = None,
    ) -> torch.Tensor:
        src = self.x if x is None else x
        rhs = self.weight if weight is None else weight
        if src is None or rhs is None:
            raise ValueError("bound BF12 + CSR GEMV call requires x and weight")
        return self.state.run(
            src,
            rhs,
            out=self.out if out is None else out,
            cuda_stream=cuda_stream,
        )


@dataclass(frozen=True)
class _BF12CSRGemvExecutionState:
    query: BF12CSRGemvQuery
    device: torch.device
    launcher: object
    expected_lut_u32: tuple[int, int, int, int] | None = None

    def bind(
        self,
        x: torch.Tensor | None = None,
        weight: BF12CSRWeight | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> _BF12CSRGemvCallBinding:
        if x is not None and not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor or None")
        if weight is not None and not isinstance(weight, BF12CSRWeight):
            raise TypeError("weight must be a BF12CSRWeight or None")
        if out is not None and not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch.Tensor or None")
        return _BF12CSRGemvCallBinding(state=self, x=x, weight=weight, out=out)

    def prepare_call(
        self,
        x: torch.Tensor,
        weight: BF12CSRWeight,
        *,
        out: torch.Tensor | None = None,
    ) -> PreparedCall:
        binding = self.bind(x, weight, out=out)
        return PreparedCall(run=binding.run, output=out, owners=(binding,))

    def run_raw(
        self,
        x: torch.Tensor,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        lut0: int,
        lut1: int,
        lut2: int,
        lut3: int,
        *,
        out: torch.Tensor | None = None,
        cuda_stream: object | None = None,
        _check_autograd: bool = True,
    ) -> torch.Tensor:
        query = self.query
        expected_dtype = getattr(torch, query.output_dtype)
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
            expected_n=query.out_features,
            expected_k=query.in_features,
            expected_output_dtype=expected_dtype,
            expected_device=self.device,
            expected_max_rows=query.max_rows,
            expected_lut_u32=self.expected_lut_u32,
            cuda_stream=cuda_stream,
            check_autograd=_check_autograd,
        )

        caller_owned_out = out is not None
        if out is None:
            stream_ctx = (
                _stream_context_from_int(self.device, stream_int)
                if cuda_stream is not None
                else nullcontext()
            )
            with torch.cuda.device(self.device), stream_ctx:
                out = torch.empty(
                    (x.shape[0], query.out_features),
                    dtype=expected_dtype,
                    device=self.device,
                )
        if x.shape[0] == 0:
            return out
        return self.launcher._run_unchecked(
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
            bump_version=caller_owned_out,
        )

    def run(
        self,
        x: torch.Tensor,
        weight: BF12CSRWeight,
        *,
        out: torch.Tensor | None = None,
        cuda_stream: object | None = None,
    ) -> torch.Tensor:
        if not isinstance(weight, BF12CSRWeight):
            raise TypeError("weight must be a BF12CSRWeight")
        if weight.shape != (self.query.out_features, self.query.in_features):
            raise ValueError("weight geometry differs from preparation")
        lut0, lut1, lut2, lut3 = weight.lut_u32
        return self.run_raw(
            x,
            weight.packed_dense,
            weight.csr_row_ptr,
            weight.csr_col_val,
            lut0,
            lut1,
            lut2,
            lut3,
            out=out,
            cuda_stream=cuda_stream,
        )


def plan(
    query: BF12CSRGemvQuery,
    *,
    invocation=FrozenMapping(),
    override=None,
) -> Plan:
    """Declare a prepared BF12 + CSR GEMV plan for ``PreparationSession``."""
    if not isinstance(query, BF12CSRGemvQuery):
        raise TypeError("BF12 + CSR GEMV plan requires BF12CSRGemvQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("BF12 + CSR GEMV has no invocation metadata")
    TUNING.validate_query(query, None)
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.gemm.bf12_csr_gemv._preparation:compile_gemv",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, device):
        ordinal = _validate_cuda_ordinal(
            getattr(device, "ordinal", None), name="device.ordinal"
        )
        cuda_device = torch.device("cuda", ordinal)
        with torch.cuda.device(cuda_device):
            programs = compile_gemv(
                compile_query,
                TUNING.encode_config(selection.config),
                ordinal,
            )
            load_programs(programs)
        return attach_programs(
            _BF12CSRGemvExecutionState(
                query=query,
                device=cuda_device,
                launcher=programs["gemv"],
                expected_lut_u32=(
                    None if query.exp_lut is None else pack_exp_lut_u32(query.exp_lut)
                ),
            ),
            programs,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=True,
        _compile_jobs=compile_jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )


def _check_fake_output_disjoint(
    out: torch.Tensor,
    inputs: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    out_numel = out.numel()
    if statically_known_true(out_numel == 0):
        return
    out_storage = out.untyped_storage()._cdata
    out_start = out.storage_offset() * out.element_size()
    out_end = out_start + out_numel * out.element_size()
    for name, tensor in inputs:
        if tensor.device != out.device:
            continue
        t_numel = tensor.numel()
        if statically_known_true(t_numel == 0):
            continue
        if tensor.untyped_storage()._cdata != out_storage:
            continue
        t_start = tensor.storage_offset() * tensor.element_size()
        t_end = t_start + t_numel * tensor.element_size()
        if statically_known_true(out_end <= t_start) or statically_known_true(
            t_end <= out_start
        ):
            continue
        if statically_known_true(out_start < t_end) and statically_known_true(
            t_start < out_end
        ):
            raise ValueError(f"out must not overlap read-only tensor {name}")


def _check_fake_alignment(name: str, tensor: torch.Tensor, alignment: int) -> None:
    if statically_known_true(tensor.numel() == 0):
        return
    byte_offset = tensor.storage_offset() * tensor.element_size()
    if statically_known_false(byte_offset % alignment == 0):
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def _validate_fake_operands(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    *,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
):
    query: BF12CSRGemvQuery | None = None
    plan_device: torch.device | None = None
    if not isinstance(plan_handle, torch.SymInt):
        if isinstance(plan_handle, bool) or not isinstance(plan_handle, int):
            raise TypeError(
                f"plan_handle must be an int, got {type(plan_handle).__name__}"
            )
        plan_obj = plan_from_handle(plan_handle)
        if plan_obj.component_id != "gemm.bf12_csr_gemv":
            raise ValueError(
                f"plan is for component {plan_obj.component_id!r}, "
                f"expected 'gemm.bf12_csr_gemv'"
            )
        query = plan_obj.query
        if plan_obj._prepared is not None:
            if plan_obj._prepared.closed:
                raise RuntimeError("plan has been closed")
            plan_device = getattr(plan_obj._prepared.state, "device", None)

    expected_luts = (
        pack_exp_lut_u32(query.exp_lut)
        if query is not None and query.exp_lut is not None
        else None
    )
    for idx, (name, word) in enumerate(
        (("lut0", lut0), ("lut1", lut1), ("lut2", lut2), ("lut3", lut3))
    ):
        if isinstance(word, torch.SymInt):
            continue
        validated_word = _validate_lut_word(name, word)
        if idx == 3:
            _validate_lut_outlier_slot(name, validated_word)
        if expected_luts is not None and validated_word != expected_luts[idx]:
            raise ValueError("weight exp_lut differs from LUT-specialized preparation")

    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"x must reside on a CUDA or meta device, got {x.device}")
    if (
        packed_dense.device != x.device
        or csr_row_ptr.device != x.device
        or csr_col_val.device != x.device
    ):
        raise ValueError("weight tensors must share a device with x")
    if plan_device is not None and x.device.type == "cuda" and x.device != plan_device:
        raise ValueError("x device differs from the prepared device")

    if x.dtype != torch.bfloat16 or x.ndim != 2 or not _is_contiguous_symbolic(x):
        raise ValueError("x must be contiguous 2-D bfloat16")
    if x.is_neg():
        raise ValueError("x must not be a lazy negative view")
    _check_fake_alignment("x", x, 16)
    if (
        packed_dense.dtype != torch.uint8
        or packed_dense.ndim != 3
        or not _is_contiguous_symbolic(packed_dense)
        or packed_dense.is_neg()
    ):
        raise ValueError("packed_dense must be contiguous 3-D uint8")
    _check_fake_alignment("packed_dense", packed_dense, 32)
    if statically_known_false(packed_dense.shape[2] == BF12_CHUNK_BYTES):
        raise ValueError(
            f"packed_dense last dimension must be {BF12_CHUNK_BYTES}, "
            f"got {packed_dense.shape[2]}"
        )
    if (
        csr_row_ptr.dtype != torch.int32
        or csr_row_ptr.ndim != 1
        or not _is_contiguous_symbolic(csr_row_ptr)
        or csr_row_ptr.is_neg()
    ):
        raise ValueError("csr_row_ptr must be contiguous 1-D int32")
    _check_fake_alignment("csr_row_ptr", csr_row_ptr, 4)
    if (
        csr_col_val.dtype != torch.uint32
        or csr_col_val.ndim != 1
        or not _is_contiguous_symbolic(csr_col_val)
        or csr_col_val.is_neg()
    ):
        raise ValueError("csr_col_val must be contiguous 1-D uint32")
    _check_fake_alignment("csr_col_val", csr_col_val, 4)
    if statically_known_true(csr_col_val.shape[0] > _MAX_INT32):
        raise ValueError(
            f"csr_col_val length {csr_col_val.shape[0]} exceeds int32 capacity"
        )

    n_tiles = packed_dense.shape[0]
    k_chunks = packed_dense.shape[1]
    n = n_tiles * BF12_TILE_N
    k = k_chunks * BF12_CHUNK_K

    if statically_known_true(n_tiles <= 0) or statically_known_true(n > BF12_MAX_N):
        raise ValueError(f"packed_dense out_features {n} out of supported range")
    if statically_known_true(k_chunks <= 0) or statically_known_true(k > BF12_MAX_K):
        raise ValueError(f"packed_dense in_features {k} out of supported range")
    if statically_known_false(x.shape[1] == k):
        raise ValueError(
            f"x K dimension {x.shape[1]} disagrees with packed_dense in_features {k}"
        )
    if statically_known_false(csr_row_ptr.shape[0] == n + 1):
        raise ValueError(
            f"csr_row_ptr length {csr_row_ptr.shape[0]} must equal {n + 1}"
        )

    if query is not None:
        if statically_known_false(n == query.out_features):
            raise ValueError(
                f"packed_dense out_features {n} differs from prepared {query.out_features}"
            )
        if statically_known_false(k == query.in_features):
            raise ValueError(
                f"packed_dense in_features {k} differs from prepared {query.in_features}"
            )
        if statically_known_true(x.shape[0] > query.max_rows):
            raise ValueError("x shape exceeds its declared preparation geometry")

    if out is None:
        if output_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"BF12 + CSR GEMV supports output_dtype bfloat16 or float32, got {output_dtype!r}"
            )
        if query is not None and output_dtype != getattr(torch, query.output_dtype):
            raise ValueError("output_dtype differs from preparation")
        _check_autograd_contract(x)
        return n

    if out.device != x.device:
        raise ValueError("out device differs from x device")
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"BF12 + CSR GEMV supports output_dtype bfloat16 or float32, got {out.dtype!r}"
        )
    if query is not None and out.dtype != getattr(torch, query.output_dtype):
        raise ValueError("out dtype differs from preparation")
    if out.ndim != 2 or not _is_contiguous_symbolic(out) or out.is_neg():
        raise ValueError("out must be contiguous 2-D storage matching preparation")
    _check_fake_alignment("out", out, 16)
    if statically_known_false(out.shape[0] == x.shape[0]) or statically_known_false(
        out.shape[1] == n
    ):
        raise ValueError(
            f"out shape {tuple(out.shape)} disagrees with {(x.shape[0], n)}"
        )
    _check_fake_output_disjoint(
        out,
        (
            ("x", x),
            ("packed_dense", packed_dense),
            ("csr_row_ptr", csr_row_ptr),
            ("csr_col_val", csr_col_val),
        ),
    )
    _check_autograd_contract(x, out)
    return n


_AUTOGRAD_VALIDATED = threading.local()


def _make_autograd_validation_token(
    x: torch.Tensor,
    out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, bool, bool, bool, bool] | None:
    # Disable token reuse whenever any TorchDispatchMode is active so nested or
    # intercepting dispatch modes cannot share or consume another invocation's token.
    if torch._C._len_torch_dispatch_stack() > 0:
        return None
    return (
        x,
        out,
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        x.requires_grad,
        False if out is None else out.requires_grad,
    )


def _consume_autograd_validated(
    x: torch.Tensor,
    out: torch.Tensor | None,
) -> bool:
    # Always revalidate at the backend boundary whenever a forward-AD dual level
    # or TorchDispatchMode is active so tangent injection or nested dispatch
    # interception cannot reuse the token.
    if (
        torch.autograd.forward_ad._current_level >= 0
        or torch._C._len_torch_dispatch_stack() > 0
    ):
        _AUTOGRAD_VALIDATED.token = None
        return False
    token = getattr(_AUTOGRAD_VALIDATED, "token", None)
    if (
        token is not None
        and token[0] is x
        and token[1] is out
        and token[2] == torch.is_grad_enabled()
        and token[3] == torch.is_inference_mode_enabled()
        and token[4] == x.requires_grad
        and token[5] == (False if out is None else out.requires_grad)
    ):
        _AUTOGRAD_VALIDATED.token = None
        return True
    return False


@torch.library.custom_op("b12x::bf12_csr_gemv", mutates_args=())
def bf12_csr_gemv_op(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.bf12_csr_gemv", x.device
    )
    if output_dtype != getattr(torch, state.query.output_dtype):
        raise ValueError("output_dtype differs from preparation")
    return state.run_raw(
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        _check_autograd=not _consume_autograd_validated(x, None),
    )


@bf12_csr_gemv_op.register_fake
def _bf12_csr_gemv_op_fake(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    n = _validate_fake_operands(
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
        output_dtype=output_dtype,
    )
    return x.new_empty((x.shape[0], n), dtype=output_dtype)


def _bf12_csr_gemv_op_autograd(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    _check_no_neg_views(x, packed_dense, csr_row_ptr, csr_col_val)
    _check_autograd_contract(x)
    prev = getattr(_AUTOGRAD_VALIDATED, "token", None)
    _AUTOGRAD_VALIDATED.token = _make_autograd_validation_token(x, None)
    try:
        return bf12_csr_gemv_op._opoverload.redispatch(
            keyset & torch._C._after_autograd_keyset,
            x,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            lut0,
            lut1,
            lut2,
            lut3,
            plan_handle,
            output_dtype,
        )
    finally:
        _AUTOGRAD_VALIDATED.token = prev


def _bf12_csr_gemv_op_negative(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    _check_no_neg_views(x, packed_dense, csr_row_ptr, csr_col_val)
    return bf12_csr_gemv_op._opoverload.redispatch(
        keyset.remove(torch._C.DispatchKey.Negative),
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
        output_dtype,
    )


bf12_csr_gemv_op._lib.impl(
    "bf12_csr_gemv",
    _bf12_csr_gemv_op_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
bf12_csr_gemv_op._lib.impl(
    "bf12_csr_gemv",
    _bf12_csr_gemv_op_negative,
    "Negative",
    with_keyset=True,
    allow_override=True,
)


@torch.library.custom_op("b12x::bf12_csr_gemv_out", mutates_args=("out",))
def bf12_csr_gemv_out_op(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.bf12_csr_gemv", x.device
    )
    state.run_raw(
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        out=out,
        _check_autograd=not _consume_autograd_validated(x, out),
    )


@bf12_csr_gemv_out_op.register_fake
def _bf12_csr_gemv_out_op_fake(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    _validate_fake_operands(
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
        out=out,
    )


def _bf12_csr_gemv_out_op_autograd(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    _check_no_neg_views(x, packed_dense, csr_row_ptr, csr_col_val, out)
    _check_autograd_contract(x, out)
    prev = getattr(_AUTOGRAD_VALIDATED, "token", None)
    _AUTOGRAD_VALIDATED.token = _make_autograd_validation_token(x, out)
    try:
        bf12_csr_gemv_out_op._opoverload.redispatch(
            keyset & torch._C._after_autograd_keyset,
            x,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            out,
            lut0,
            lut1,
            lut2,
            lut3,
            plan_handle,
        )
    finally:
        _AUTOGRAD_VALIDATED.token = prev


def _bf12_csr_gemv_out_op_ad_inplace_or_view(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    # Override PyTorch's default ADInplaceOrView kernel so M == 0 calls do not
    # bump out._version; actual M > 0 writes bump the written destination tensor
    # once at the backend execution boundary (including below ADInplaceOrView).
    next_ks = keyset & torch._C._after_ADInplaceOrView_keyset
    bf12_csr_gemv_out_op._opoverload.redispatch(
        next_ks,
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        out,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
    )


def _bf12_csr_gemv_out_op_negative(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    _check_no_neg_views(x, packed_dense, csr_row_ptr, csr_col_val, out)
    bf12_csr_gemv_out_op._opoverload.redispatch(
        keyset.remove(torch._C.DispatchKey.Negative),
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        out,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
    )


bf12_csr_gemv_out_op._lib.impl(
    "bf12_csr_gemv_out",
    _bf12_csr_gemv_out_op_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
bf12_csr_gemv_out_op._lib.impl(
    "bf12_csr_gemv_out",
    _bf12_csr_gemv_out_op_ad_inplace_or_view,
    "ADInplaceOrView",
    with_keyset=True,
    allow_override=True,
)
bf12_csr_gemv_out_op._lib.impl(
    "bf12_csr_gemv_out",
    _bf12_csr_gemv_out_op_negative,
    "Negative",
    with_keyset=True,
    allow_override=True,
)


@torch.library.custom_op("b12x::bf12_csr_gemv_out_empty", mutates_args=())
def bf12_csr_gemv_out_empty_op(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.bf12_csr_gemv", x.device
    )
    if x.ndim != 2 or x.shape[0] != 0:
        raise ValueError("bf12_csr_gemv_out_empty requires zero-row x")
    state.run_raw(
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        out=out,
        _check_autograd=not _consume_autograd_validated(x, out),
    )


@bf12_csr_gemv_out_empty_op.register_fake
def _bf12_csr_gemv_out_empty_op_fake(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    if x.ndim != 2 or statically_known_false(x.shape[0] == 0):
        raise ValueError("bf12_csr_gemv_out_empty requires zero-row x")
    _validate_fake_operands(
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
        out=out,
    )


def _bf12_csr_gemv_out_empty_op_autograd(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    _check_no_neg_views(x, packed_dense, csr_row_ptr, csr_col_val, out)
    _check_autograd_contract(x, out)
    prev = getattr(_AUTOGRAD_VALIDATED, "token", None)
    _AUTOGRAD_VALIDATED.token = _make_autograd_validation_token(x, out)
    try:
        bf12_csr_gemv_out_empty_op._opoverload.redispatch(
            keyset & torch._C._after_autograd_keyset,
            x,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            out,
            lut0,
            lut1,
            lut2,
            lut3,
            plan_handle,
        )
    finally:
        _AUTOGRAD_VALIDATED.token = prev


def _bf12_csr_gemv_out_empty_op_negative(
    keyset: torch._C.DispatchKeySet,
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    _check_no_neg_views(x, packed_dense, csr_row_ptr, csr_col_val, out)
    bf12_csr_gemv_out_empty_op._opoverload.redispatch(
        keyset.remove(torch._C.DispatchKey.Negative),
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        out,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
    )


bf12_csr_gemv_out_empty_op._lib.impl(
    "bf12_csr_gemv_out_empty",
    _bf12_csr_gemv_out_empty_op_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
bf12_csr_gemv_out_empty_op._lib.impl(
    "bf12_csr_gemv_out_empty",
    _bf12_csr_gemv_out_empty_op_negative,
    "Negative",
    with_keyset=True,
    allow_override=True,
)
_register_effectful_op(bf12_csr_gemv_out_empty_op._opoverload, EffectType.ORDERED)


__all__ = [
    "bf12_csr_gemv_op",
    "bf12_csr_gemv_out_empty_op",
    "bf12_csr_gemv_out_op",
    "compile_gemv",
    "plan",
    "query_from_call",
]
