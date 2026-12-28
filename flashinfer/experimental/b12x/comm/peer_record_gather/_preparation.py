"""Metadata-only peer record declarations and prepared Triton launchers."""

from dataclasses import dataclass
import math

import torch
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

from b12x._lib.compile_plan import attach_programs, load_programs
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

_BYTE_CHUNK = 4096
_WORD_CHUNK = 4096
_MAX_GRID_Y = 65535


@dataclass(frozen=True, kw_only=True)
class PeerRecordGatherQuery:
    rows: int
    topk: int
    world_size: int
    peer_records: int
    record_bytes: int = 576

    def __post_init__(self):
        values = (
            self.rows,
            self.topk,
            self.world_size,
            self.peer_records,
            self.record_bytes,
        )
        if any(type(v) is not int or v <= 0 for v in values):
            raise ValueError("peer record dimensions must be positive integers")
        if max(self.rows * self.topk, *values) >= 2**31:
            raise ValueError("peer record extents exceed int32 indexing")
        if max(self.rows * self.topk, self.peer_records) * self.record_bytes >= 2**63:
            raise ValueError("peer record byte extents exceed int64 indexing")


TUNING = make_fixed_contract(
    component_id="comm.peer_record_gather",
    query_type=PeerRecordGatherQuery,
    backend="triton",
)


def _resolve_cuda_ordinal(ordinal) -> int:
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError(
            f"CUDA device ordinal must be a non-negative integer, got {ordinal!r}"
        )
    return ordinal


def _validate_plan_device(device, component_name: str) -> torch.device:
    if isinstance(device, bool):
        raise TypeError(f"{component_name} device must be a CUDA torch.device")
    try:
        resolved = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{component_name} requires a valid CUDA device") from exc
    if resolved.type != "cuda":
        raise ValueError(f"{component_name} requires CUDA")
    if resolved.index is not None and resolved.index < 0:
        raise ValueError(f"{component_name} requires a non-negative CUDA device index")
    return resolved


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


def _check_fake_disjoint(left: torch.Tensor, right: torch.Tensor, message: str) -> None:
    left = _unwrap_tracing_tensor(left)
    right = _unwrap_tracing_tensor(right)
    l_elem = int(left.element_size())
    r_elem = int(right.element_size())
    l_span = left.numel() * l_elem
    r_span = right.numel() * r_elem
    if statically_known_true(l_span == 0) or statically_known_true(r_span == 0):
        return
    if left is right:
        if statically_known_true(l_span > 0):
            raise ValueError(message)
        torch._check(l_span == 0, lambda: message)
        return
    if left.device != right.device:
        return
    if left.untyped_storage()._cdata != right.untyped_storage()._cdata:
        return
    l_lo = left.storage_offset() * l_elem
    r_lo = right.storage_offset() * r_elem
    l_hi = l_lo + l_span
    r_hi = r_lo + r_span
    if statically_known_true(l_hi <= r_lo) or statically_known_true(r_hi <= l_lo):
        return
    if statically_known_true(l_lo < r_hi) and statically_known_true(r_lo < l_hi):
        raise ValueError(message)
    disjoint = (l_span == 0) | (r_span == 0) | (l_hi <= r_lo) | (r_hi <= l_lo)
    if statically_known_false(disjoint):
        raise ValueError(message)
    if not statically_known_true(disjoint):
        torch._check(disjoint, lambda: message)


def _check_alias_contract(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
    fake: bool = False,
) -> None:
    tensors = tuple(t for _, t in (*mutable, *read_only))
    if fake or any(_is_fake_or_meta(t) for t in tensors):
        for index, (left_name, left) in enumerate(mutable):
            for right_name, right in mutable[index + 1 :]:
                _check_fake_disjoint(
                    left,
                    right,
                    f"mutable buffers {left_name} and {right_name} must not overlap",
                )
            for right_name, right in read_only:
                _check_fake_disjoint(
                    left,
                    right,
                    f"mutable buffer {left_name} must not overlap read-only "
                    f"tensor {right_name}",
                )
        return

    from b12x.sequence.ple_hash._contracts import _require_mutation_alias_contract

    _require_mutation_alias_contract(mutable=mutable, read_only=read_only)


def _is_integer_monomial(expr) -> bool:
    if expr.is_Symbol:
        return True
    if expr.is_Pow:
        base, exp = expr.as_base_exp()
        return base.is_Symbol and exp.is_Integer and int(exp) >= 1
    if expr.is_Mul:
        return all(_is_integer_monomial(arg) for arg in expr.args)
    return False


def _symbolic_divisibility_status(value, modulus: int) -> bool | None:
    if isinstance(value, int):
        return (value % modulus) == 0
    if isinstance(value, torch.SymInt):
        import sympy

        expr = sympy.expand(value.node.expr)
        const = 0
        var_gcd = modulus
        all_divisible = True
        for term in sympy.Add.make_args(expr):
            if term.is_Integer:
                const += int(term)
                continue
            coeff, rest = term.as_coeff_Mul()
            if coeff.is_Integer and _is_integer_monomial(rest):
                c = int(coeff)
                var_gcd = math.gcd(var_gcd, abs(c))
                if c % modulus != 0:
                    all_divisible = False
            else:
                return None
        if all_divisible:
            return (const % modulus) == 0
        if const % var_gcd != 0:
            return False
    return None


def _need(
    name, tensor, shape, dtypes, device, *, align_bytes: int = 0, fake: bool = False
):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.layout != torch.strided or tensor.is_nested:
        raise ValueError(f"{name} must be a strided non-nested tensor")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not be a lazy negated or conjugated view")

    if len(tensor.shape) != len(shape):
        raise ValueError(f"{name} must have shape {shape}")
    for actual_dim, expected_dim in zip(tensor.shape, shape):
        dim_matches = actual_dim == expected_dim
        if statically_known_false(dim_matches):
            raise ValueError(f"{name} must have shape {shape}")
        if not statically_known_true(dim_matches):
            torch._check(dim_matches, lambda: f"{name} must have shape {shape}")
    if tensor.dtype not in dtypes:
        raise TypeError(f"{name} must have dtype in {dtypes}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")

    raw = _unwrap_tracing_tensor(tensor)
    elem_size = int(raw.element_size())
    required_align = max(align_bytes, elem_size)
    offset = raw.storage_offset()
    if align_bytes > 1:
        byte_offset = offset * elem_size
        status = _symbolic_divisibility_status(byte_offset, align_bytes)
        if status is False:
            raise ValueError(f"{name} must be {align_bytes}-byte aligned")
        if status is None:
            aligned = (byte_offset % align_bytes) == 0
            if statically_known_false(aligned):
                raise ValueError(f"{name} must be {align_bytes}-byte aligned")
            if not statically_known_true(aligned):
                torch._check(
                    aligned,
                    lambda: f"{name} must be {align_bytes}-byte aligned",
                )
    if not raw.is_meta:
        span_bytes = raw.numel() * elem_size
        nbytes = raw.untyped_storage().nbytes()
        if not statically_known_true(span_bytes == 0):
            in_bounds = offset * elem_size + span_bytes <= nbytes
            if statically_known_false(in_bounds):
                raise ValueError(f"{name} exceeds its backing storage bounds")
            if not statically_known_true(in_bounds):
                torch._check(
                    in_bounds,
                    lambda: f"{name} exceeds its backing storage bounds",
                )
    if not fake:
        ptr = _safe_data_ptr(raw, unwrapped=True)
        if (
            ptr is not None
            and required_align > 1
            and raw.numel() > 0
            and ptr % required_align != 0
        ):
            raise ValueError(f"{name} must be {required_align}-byte aligned")


def _as_word_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.int32)


def _as_int64_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.int64)


def _as_uint8_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.uint8)


def _validate(
    query, device, peer_bases, owners, slots, counts, out, *, fake: bool = False
):
    _check_autograd_contract(
        mutable=(("out", out),),
        read_only=(
            ("peer_bases", peer_bases),
            ("owners", owners),
            ("slots", slots),
            ("counts", counts),
        ),
        op_name="peer record gather",
    )
    if query is None:
        if not isinstance(peer_bases, torch.Tensor):
            raise TypeError("peer_bases must be a torch.Tensor")
        if not isinstance(owners, torch.Tensor):
            raise TypeError("owners must be a torch.Tensor")
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch.Tensor")
        if peer_bases.ndim != 1:
            raise ValueError("peer_bases must be rank-1")
        if owners.ndim != 2:
            raise ValueError("owners must be rank-2")
        if out.ndim != 3:
            raise ValueError("out must be rank-3")
        world_size = peer_bases.shape[0]
        rows, topk = owners.shape
        record_bytes = out.shape[2]
        align_bytes = 4 if (type(record_bytes) is int and record_bytes % 4 == 0) else 1
    else:
        world_size = query.world_size
        rows = query.rows
        topk = query.topk
        record_bytes = query.record_bytes
        align_bytes = 4 if query.record_bytes % 4 == 0 else 1
    _need(
        "peer_bases",
        peer_bases,
        (world_size,),
        (torch.int64, torch.uint64),
        device,
        fake=fake,
    )
    _need("owners", owners, (rows, topk), (torch.int32,), device, fake=fake)
    _need("slots", slots, (rows, topk), (torch.int32,), device, fake=fake)
    _need("counts", counts, (rows,), (torch.int32,), device, fake=fake)
    _need(
        "out",
        out,
        (rows, topk, record_bytes),
        (torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2),
        device,
        align_bytes=align_bytes,
        fake=fake,
    )
    _check_alias_contract(
        mutable=(("out", out),),
        read_only=(
            ("peer_bases", peer_bases),
            ("owners", owners),
            ("slots", slots),
            ("counts", counts),
        ),
        fake=fake,
    )


@dataclass(frozen=True)
class _State:
    query: PeerRecordGatherQuery
    device: torch.device
    launcher: object
    word_mode: int = 0
    tile: int = 8

    def run(self, peer_bases, owners, slots, counts, out):
        import triton

        _validate(self.query, self.device, peer_bases, owners, slots, counts, out)
        q = self.query
        with torch.cuda.device(self.device):
            if self.word_mode == 1:
                from b12x._lib.utils.device import get_active_sm_count

                words = q.record_bytes // 4
                waves = int(get_active_sm_count(self.device))
                grid = min(triton.cdiv(q.rows * q.topk, self.tile), 4 * waves)
                self.launcher[(grid, 1, 1)](
                    _as_int64_view(peer_bases),
                    owners,
                    slots,
                    counts,
                    _as_word_view(out),
                    q.rows * q.topk,
                    q.topk,
                    q.world_size,
                    q.peer_records,
                    words,
                    self.tile,
                    triton.next_power_of_2(words),
                )
            elif self.word_mode == 2:
                words = q.record_bytes // 4
                splits = min(triton.cdiv(words, self.tile), _MAX_GRID_Y)
                self.launcher[(q.rows * q.topk, splits, 1)](
                    _as_int64_view(peer_bases),
                    owners,
                    slots,
                    counts,
                    _as_word_view(out),
                    q.topk,
                    q.world_size,
                    q.peer_records,
                    words,
                    self.tile,
                )
            else:
                block = min(triton.next_power_of_2(q.record_bytes), _BYTE_CHUNK)
                splits = min(triton.cdiv(q.record_bytes, block), _MAX_GRID_Y)
                self.launcher[(q.rows * q.topk, splits, 1)](
                    _as_int64_view(peer_bases),
                    owners,
                    slots,
                    counts,
                    _as_uint8_view(out),
                    q.topk,
                    q.world_size,
                    q.peer_records,
                    q.record_bytes,
                    block,
                )
        return out


@program_cache(scope="preparation")
def compile_gather(payload, ordinal):
    import triton
    from ._kernel import (
        _gather_records,
        _gather_records_words,
        _gather_records_words_chunked,
    )

    ordinal = _resolve_cuda_ordinal(ordinal)
    q = PeerRecordGatherQuery(**dict(payload))
    with torch.cuda.device(ordinal):
        device = torch.device("cuda", ordinal)
        if q.record_bytes % 4 == 0 and q.record_bytes <= 4096:
            words = q.record_bytes // 4
            tile = 8
            from b12x._lib.utils.device import get_active_sm_count

            total = q.rows * q.topk
            waves = int(get_active_sm_count(device))
            grid = min(triton.cdiv(total, tile), 4 * waves)
            launcher = _gather_records_words.warmup(
                torch.int64,
                torch.int32,
                torch.int32,
                torch.int32,
                torch.int32,
                total,
                q.topk,
                q.world_size,
                q.peer_records,
                words,
                tile,
                triton.next_power_of_2(words),
                grid=(grid,),
                num_warps=4,
            )
            return attach_programs(_State(q, device, launcher, 1, tile), launcher)
        if q.record_bytes % 4 == 0:
            words = q.record_bytes // 4
            chunk = _WORD_CHUNK
            splits = min(triton.cdiv(words, chunk), _MAX_GRID_Y)
            launcher = _gather_records_words_chunked.warmup(
                torch.int64,
                torch.int32,
                torch.int32,
                torch.int32,
                torch.int32,
                q.topk,
                q.world_size,
                q.peer_records,
                words,
                chunk,
                grid=(q.rows * q.topk, splits, 1),
                num_warps=8,
            )
            return attach_programs(_State(q, device, launcher, 2, chunk), launcher)
        block = min(triton.next_power_of_2(q.record_bytes), _BYTE_CHUNK)
        splits = min(triton.cdiv(q.record_bytes, block), _MAX_GRID_Y)
        launcher = _gather_records.warmup(
            torch.int64,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.uint8,
            q.topk,
            q.world_size,
            q.peer_records,
            q.record_bytes,
            block,
            grid=(q.rows * q.topk, splits, 1),
            num_warps=4,
        )
    return attach_programs(_State(q, device, launcher), launcher)


def plan(
    query: PeerRecordGatherQuery, *, device, invocation=FrozenMapping(), override=None
):
    if not isinstance(query, PeerRecordGatherQuery):
        raise TypeError("peer record gather plan requires PeerRecordGatherQuery")
    if invocation:
        raise ValueError("peer record invocation is described by PeerRecordGatherQuery")
    target_device = _validate_plan_device(device, "peer record gather")

    def materialize(selection, detected):
        ordinal = _resolve_cuda_ordinal(getattr(detected, "ordinal", None))
        if target_device.index is not None and target_device.index != ordinal:
            raise ValueError(
                f"detected CUDA ordinal {ordinal} does not match plan device {target_device}"
            )
        state = compile_gather(TUNING.encode_query(query), ordinal)
        with torch.cuda.device(ordinal):
            load_programs(state)
        return state

    return Plan(
        contract=TUNING,
        query=query,
        override=override,
        _device=target_device,
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.comm.peer_record_gather._preparation:compile_gather",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
