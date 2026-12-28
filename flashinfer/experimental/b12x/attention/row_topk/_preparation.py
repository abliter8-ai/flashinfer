"""Compile the existing row selector from tensor metadata before capture."""

from dataclasses import dataclass

import torch
from torch.fx.experimental.symbolic_shapes import (
    guard_int,
    statically_known_false,
    statically_known_true,
)

from b12x._lib.compile_plan import attach_programs, compile_only_launches, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation._tracing import (
    is_fake_or_meta_tensor as _is_fake_or_meta,
    safe_data_ptr as _safe_data_ptr,
    unwrap_tracing_tensor as _unwrap_tracing_tensor,
)

_MAX_INT32_INDEX = 2**31 - 1
_SCAN_THREADS_PER_CTA = 1024
_MAX_SCAN_WIDTH = _MAX_INT32_INDEX - (_SCAN_THREADS_PER_CTA - 1)
_MAX_CUDA_DEVICE_INDEX = 127


@dataclass(frozen=True, kw_only=True)
class RowTopKQuery:
    rows: int
    width: int
    topk: int = 2048

    def __post_init__(self):
        values = (self.rows, self.width, self.topk)
        if any(type(v) is not int or v <= 0 for v in values):
            raise ValueError("row top-k dimensions must be positive integers")
        if self.topk not in (512, 1024, 2048):
            raise ValueError("row top-k supports K=512, 1024, or 2048")
        if (
            max(self.rows * self.width, self.rows * self.topk) >= 2**31
            or self.width > _MAX_SCAN_WIDTH
        ):
            raise ValueError("row top-k extents exceed int32 indexing")


TUNING = make_fixed_contract(
    component_id="attention.row_topk", query_type=RowTopKQuery, backend="cute"
)


def _resolve_cuda_ordinal(ordinal) -> int:
    if type(ordinal) is not int or ordinal < 0 or ordinal > _MAX_CUDA_DEVICE_INDEX:
        raise ValueError(
            f"CUDA device ordinal must be an integer in [0, {_MAX_CUDA_DEVICE_INDEX}], "
            f"got {ordinal!r}"
        )
    if torch.cuda.is_available() and ordinal >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device ordinal {ordinal} is out of range for "
            f"{torch.cuda.device_count()} available device(s)"
        )
    return ordinal


def _validate_plan_device(device) -> torch.device:
    if isinstance(device, bool):
        raise TypeError("row top-k device must be a CUDA torch.device")
    if isinstance(device, int):
        if device < 0 or device > _MAX_CUDA_DEVICE_INDEX:
            raise ValueError(
                f"row top-k CUDA device index {device} is out of range "
                f"(must be in [0, {_MAX_CUDA_DEVICE_INDEX}])"
            )
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            return torch.device("cuda")
        if device.startswith("cuda:"):
            raw_idx = device[5:]
            if (
                not raw_idx
                or not raw_idx.isascii()
                or not raw_idx.isdigit()
                or (len(raw_idx) > 1 and raw_idx[0] == "0")
            ):
                raise ValueError("row top-k requires a valid CUDA device")
            ordinal = int(raw_idx)
            if ordinal > _MAX_CUDA_DEVICE_INDEX:
                raise ValueError(
                    f"row top-k CUDA device index {ordinal} is out of range "
                    f"(must be in [0, {_MAX_CUDA_DEVICE_INDEX}])"
                )
            return torch.device("cuda", ordinal)
        try:
            resolved = torch.device(device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("row top-k requires a valid CUDA device") from exc
        if resolved.type != "cuda":
            raise ValueError("row top-k requires CUDA")
        return resolved
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError("row top-k requires CUDA")
        if device.index is not None and (
            device.index < 0 or device.index > _MAX_CUDA_DEVICE_INDEX
        ):
            raise ValueError(
                f"row top-k CUDA device index {device.index} is out of range "
                f"(must be in [0, {_MAX_CUDA_DEVICE_INDEX}])"
            )
        return device
    raise TypeError("row top-k device must be a CUDA torch.device")


def _check_autograd_contract(
    *,
    mutable: tuple[tuple[str, object], ...],
    read_only: tuple[tuple[str, object], ...],
    op_name: str,
) -> None:
    for name, tensor in mutable:
        if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
            raise RuntimeError(f"{op_name} destination {name} must not require grad")
    if torch.is_grad_enabled():
        for name, tensor in (*mutable, *read_only):
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                raise RuntimeError(
                    f"{op_name} does not support autograd for {name}; "
                    "run under torch.no_grad() or torch.inference_mode()"
                )


def _tensor_byte_span(tensor: torch.Tensor):
    return tensor.numel() * int(tensor.element_size())


def _check_fake_disjoint(
    left_name: str,
    left: torch.Tensor,
    right_name: str,
    right: torch.Tensor,
    *,
    read_only: bool,
) -> None:
    left = _unwrap_tracing_tensor(left)
    right = _unwrap_tracing_tensor(right)
    if statically_known_true(left.numel() == 0) or statically_known_true(
        right.numel() == 0
    ):
        return
    msg = (
        f"mutable buffer {left_name} must not overlap read-only tensor {right_name}"
        if read_only
        else f"mutable buffers {left_name} and {right_name} must not overlap"
    )
    if left is right:
        raise ValueError(msg)
    if left.device != right.device:
        return
    if left.untyped_storage()._cdata != right.untyped_storage()._cdata:
        return
    l_elem = int(left.element_size())
    r_elem = int(right.element_size())
    l_lo = left.storage_offset() * l_elem
    r_lo = right.storage_offset() * r_elem
    l_hi = l_lo + _tensor_byte_span(left)
    r_hi = r_lo + _tensor_byte_span(right)
    if statically_known_true(l_hi <= r_lo) or statically_known_true(r_hi <= l_lo):
        return
    if statically_known_true(l_lo < r_hi) and statically_known_true(r_lo < l_hi):
        raise ValueError(msg)
    disjoint = (l_hi <= r_lo) | (r_hi <= l_lo)
    if isinstance(disjoint, torch.SymBool) and disjoint.node.has_hint():
        if not bool(disjoint):
            raise ValueError(msg)
        return
    torch._check(disjoint, lambda _msg=msg: _msg)


def _check_alias_contract(
    *,
    mutable: tuple[tuple[str, object], ...],
    read_only: tuple[tuple[str, object], ...],
    fake: bool = False,
) -> None:
    tensors = tuple(t for _, t in (*mutable, *read_only))
    if fake or any(_is_fake_or_meta(t) for t in tensors):
        for index, (left_name, left) in enumerate(mutable):
            if not isinstance(left, torch.Tensor):
                continue
            for right_name, right in mutable[index + 1 :]:
                if isinstance(right, torch.Tensor):
                    _check_fake_disjoint(
                        left_name, left, right_name, right, read_only=False
                    )
            for right_name, right in read_only:
                if isinstance(right, torch.Tensor):
                    _check_fake_disjoint(
                        left_name, left, right_name, right, read_only=True
                    )
        return

    from b12x.sequence.ple_hash._contracts import _require_mutation_alias_contract

    _require_mutation_alias_contract(mutable=mutable, read_only=read_only)


def _need(name, tensor, shape, dtype, device, *, fake: bool = False):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.layout != torch.strided or tensor.is_nested:
        raise ValueError(f"{name} must be a strided non-nested tensor")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not be a lazy negated or conjugated view")
    if tensor.ndim != len(shape):
        raise ValueError(f"{name} must have shape {shape}")
    for actual_dim, expected_dim in zip(tensor.shape, shape):
        if statically_known_false(actual_dim == expected_dim):
            raise ValueError(f"{name} must have shape {shape}")
        if not statically_known_true(actual_dim == expected_dim):
            if isinstance(actual_dim, torch.SymInt) and actual_dim.node.has_hint():
                if guard_int(actual_dim) != expected_dim:
                    raise ValueError(f"{name} must have shape {shape}")
            else:
                torch._check(
                    actual_dim == expected_dim,
                    lambda _name=name,
                    _shape=shape: f"{_name} must have shape {_shape}",
                )
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")

    raw = _unwrap_tracing_tensor(tensor)
    elem_size = int(raw.element_size())
    if not raw.is_meta:
        required_bytes = (raw.storage_offset() + raw.numel()) * elem_size
        storage_bytes = raw.untyped_storage().nbytes()
        if statically_known_false(required_bytes <= storage_bytes):
            raise ValueError(f"{name} exceeds its backing storage")
        if not statically_known_true(required_bytes <= storage_bytes):
            cond = required_bytes <= storage_bytes
            if isinstance(cond, torch.SymBool) and cond.node.has_hint():
                if not bool(cond):
                    raise ValueError(f"{name} exceeds its backing storage")
            else:
                torch._check(
                    cond,
                    lambda _name=name: f"{_name} exceeds its backing storage",
                )

    if not fake:
        ptr = _safe_data_ptr(raw, unwrapped=True)
        if ptr is not None and ptr % elem_size != 0:
            raise ValueError(f"{name} must be {elem_size}-byte aligned")


def _validate(
    query,
    device,
    scores,
    lengths,
    gather_table,
    out_values,
    out_indices,
    *,
    fake: bool = False,
):
    if query is None:
        if not isinstance(scores, torch.Tensor):
            raise TypeError("scores must be a torch.Tensor")
        if not isinstance(out_values, torch.Tensor):
            raise TypeError("out_values must be a torch.Tensor")
        if scores.ndim != 2:
            raise ValueError("scores must be rank-2")
        if out_values.ndim != 2:
            raise ValueError("out_values must be rank-2")
        rows, width = scores.shape
        topk = out_values.shape[1]
        supported_k = (topk == 512) | (topk == 1024) | (topk == 2048)
        if statically_known_false(supported_k):
            raise ValueError("row top-k supports K=512, 1024, or 2048")
        if not statically_known_true(supported_k):
            torch._check(
                supported_k,
                lambda: "row top-k supports K=512, 1024, or 2048",
            )
    else:
        rows = query.rows
        width = query.width
        topk = query.topk
    _need("scores", scores, (rows, width), torch.float32, device, fake=fake)
    _need("lengths", lengths, (rows,), torch.int32, device, fake=fake)
    _need(
        "gather_table",
        gather_table,
        (rows, width),
        torch.int32,
        device,
        fake=fake,
    )
    _need(
        "out_values",
        out_values,
        (rows, topk),
        torch.float32,
        device,
        fake=fake,
    )
    _need(
        "out_indices",
        out_indices,
        (rows, topk),
        torch.int32,
        device,
        fake=fake,
    )
    _check_autograd_contract(
        mutable=(("out_values", out_values), ("out_indices", out_indices)),
        read_only=(
            ("scores", scores),
            ("lengths", lengths),
            ("gather_table", gather_table),
        ),
        op_name="row top-k",
    )
    _check_alias_contract(
        mutable=(("out_values", out_values), ("out_indices", out_indices)),
        read_only=(
            ("scores", scores),
            ("lengths", lengths),
            ("gather_table", gather_table),
        ),
        fake=fake,
    )


@dataclass(frozen=True)
class _State:
    query: RowTopKQuery
    device: torch.device
    launcher: object

    def run(self, scores, lengths, gather_table, out_values, out_indices):
        from b12x.attention.dsa_indexer.tiled_topk import run_row_topk

        _validate(
            self.query,
            self.device,
            scores,
            lengths,
            gather_table,
            out_values,
            out_indices,
        )
        row_logits = scores.detach() if scores.requires_grad else scores
        with torch.cuda.device(self.device):
            run_row_topk(
                row_logits=row_logits,
                lengths=lengths,
                topk=self.query.topk,
                output_values=out_values,
                output_indices=out_indices,
                output_gather_table=gather_table,
                launcher=self.launcher,
            )
        return out_values, out_indices


@program_cache(scope="preparation")
def compile_row_topk(payload, ordinal):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention.dsa_indexer.tiled_topk import run_row_topk

    ordinal = _resolve_cuda_ordinal(ordinal)
    query = RowTopKQuery(**dict(payload))
    device = torch.device("cuda", ordinal)
    launchers = {}
    with torch.cuda.device(device), FakeTensorMode(), compile_only_launches():
        scores = torch.empty(
            (query.rows, query.width), dtype=torch.float32, device=device
        )
        lengths = torch.empty((query.rows,), dtype=torch.int32, device=device)
        gather = torch.empty(
            (query.rows, query.width), dtype=torch.int32, device=device
        )
        values = torch.empty(
            (query.rows, query.topk), dtype=torch.float32, device=device
        )
        indices = torch.empty(
            (query.rows, query.topk), dtype=torch.int32, device=device
        )
        run_row_topk(
            row_logits=scores,
            lengths=lengths,
            topk=query.topk,
            output_values=values,
            output_indices=indices,
            output_gather_table=gather,
            launcher_sink=launchers,
        )
    launcher = launchers.get(("row", True, True))
    if launcher is None:
        raise RuntimeError("row top-k compilation did not produce a launcher")
    return attach_programs(_State(query, device, launcher), launcher)


def plan(query: RowTopKQuery, *, device, invocation=FrozenMapping(), override=None):
    if not isinstance(query, RowTopKQuery):
        raise TypeError("row top-k plan requires RowTopKQuery")
    if invocation:
        raise ValueError("row top-k invocation is fully described by RowTopKQuery")
    resolved_device = _validate_plan_device(device)
    plan_device = None if resolved_device.index is None else resolved_device

    def materialize(selection, detected):
        ordinal = _resolve_cuda_ordinal(getattr(detected, "ordinal", None))
        if resolved_device.index is not None and resolved_device.index != ordinal:
            raise ValueError(
                f"row top-k plan device {resolved_device} does not match "
                f"detected device cuda:{ordinal}"
            )
        with torch.cuda.device(ordinal):
            state = compile_row_topk(TUNING.encode_query(query), ordinal)
            load_programs(state)
        return state

    return Plan(
        contract=TUNING,
        query=query,
        override=override,
        _device=plan_device,
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.attention.row_topk._preparation:compile_row_topk",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
