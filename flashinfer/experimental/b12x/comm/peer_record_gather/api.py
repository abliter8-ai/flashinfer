"""Experimental prepared gathering from addressable peer record allocations.

``peer_bases`` contains one device address per peer, each covering at least
``peer_records * record_bytes`` bytes. When ``record_bytes`` is divisible by 4,
active peer base addresses and ``out`` must be 4-byte aligned. The caller
retains the allocations and ensures peer access and producer completion before
launch. Peer storage must not overlap the output. Each row reads its first
``counts[row]`` selections. Negative or out-of-range owner/slot entries, null
peer bases, and inactive selections produce zero bytes without loading peer
storage. FP8 outputs preserve bytes without numeric conversion.
"""

from dataclasses import dataclass

import torch

from b12x._lib.gating import has_triton
from b12x.preparation import Plan, plan_from_handle, require_prepared
from b12x.preparation._tracing import resolve_fake_plan_handle
from ._preparation import (
    PeerRecordGatherQuery,
    _check_autograd_contract,
    _validate,
    _validate_plan_device,
    plan,
)
from ._stage import InterleavedStageQuery, _validate_stage, plan_interleaved_stage


def is_supported(device=None) -> bool:
    if not has_triton() or not torch.cuda.is_available():
        return False
    if device is None:
        return True
    if isinstance(device, bool):
        return False
    if isinstance(device, int):
        return 0 <= device < torch.cuda.device_count()
    try:
        resolved = torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return False
    if resolved.type != "cuda":
        return False
    if resolved.index is not None and not (
        0 <= resolved.index < torch.cuda.device_count()
    ):
        return False
    return True


def _resolve_fake_plan(
    handle: int,
    component_id: str,
    out_device: torch.device,
    expected_query_type: type,
):
    resolved_plan = resolve_fake_plan_handle(
        handle,
        component_id=component_id,
        expected_query_type=expected_query_type,
    )
    actual = torch.device(out_device)
    if resolved_plan is None:
        if actual.type not in ("cuda", "meta"):
            raise ValueError("plan and tensor device differ")
        return None, actual
    prepared = resolved_plan._prepared
    if actual.type == "meta":
        return resolved_plan.query, actual
    if prepared is not None:
        if actual.type != "cuda" or actual.index != prepared.device.ordinal:
            raise ValueError("plan and tensor device differ")
        return resolved_plan.query, torch.device("cuda", prepared.device.ordinal)
    if actual.type != "cuda":
        raise ValueError("plan and tensor device differ")
    plan_device = getattr(resolved_plan, "_device", None)
    if plan_device is not None:
        target = _validate_plan_device(plan_device, component_id)
        if target.index is not None:
            if actual.index != target.index:
                raise ValueError("plan and tensor device differ")
            return resolved_plan.query, torch.device("cuda", target.index)
    return resolved_plan.query, actual


@torch.library.custom_op("b12x::peer_record_gather", mutates_args=("out",))
def _gather(
    handle: int,
    peer_bases: torch.Tensor,
    owners: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "comm.peer_record_gather", out.device
    )
    state.run(peer_bases, owners, slots, counts, out)


@_gather.register_fake
def _fake(handle, peer_bases, owners, slots, counts, out):
    query, device = _resolve_fake_plan(
        handle, "comm.peer_record_gather", out.device, PeerRecordGatherQuery
    )
    _validate(
        query,
        device,
        peer_bases,
        owners,
        slots,
        counts,
        out,
        fake=True,
    )
    return None


def _gather_autograd(
    keyset,
    handle: int,
    peer_bases: torch.Tensor,
    owners: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
) -> None:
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
    with torch._C._AutoDispatchBelowAutograd():
        torch.ops.b12x.peer_record_gather.default.redispatch(
            keyset & torch._C._after_autograd_keyset,
            handle,
            peer_bases,
            owners,
            slots,
            counts,
            out,
        )


def gather(plan: Plan, peer_bases, owners, physical_slots, counts, out):
    if not isinstance(plan, Plan):
        raise TypeError("peer record gather requires a Plan")
    _gather(plan.handle, peer_bases, owners, physical_slots, counts, out)
    return out


@torch.library.custom_op("b12x::stage_interleaved_records", mutates_args=("out",))
def _stage_interleaved_records(
    handle: int,
    peer_bases: torch.Tensor,
    table: torch.Tensor,
    end: torch.Tensor,
    tokens: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    first: bool,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "comm.interleaved_record_stage", out.device
    )
    state.run(peer_bases, table, end, tokens, slots, counts, out, first)


@_stage_interleaved_records.register_fake
def _fake_stage(handle, peer_bases, table, end, tokens, slots, counts, out, first):
    query, device = _resolve_fake_plan(
        handle, "comm.interleaved_record_stage", out.device, InterleavedStageQuery
    )
    _validate_stage(
        query,
        device,
        peer_bases,
        table,
        end,
        tokens,
        slots,
        counts,
        out,
        first,
        fake=True,
    )
    return None


def _stage_autograd(
    keyset,
    handle: int,
    peer_bases: torch.Tensor,
    table: torch.Tensor,
    end: torch.Tensor,
    tokens: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    first: bool,
) -> None:
    _check_autograd_contract(
        mutable=(("out", out),),
        read_only=(
            ("peer_bases", peer_bases),
            ("table", table),
            ("end", end),
            ("tokens", tokens),
            ("slots", slots),
            ("counts", counts),
        ),
        op_name="interleaved record staging",
    )
    with torch._C._AutoDispatchBelowAutograd():
        torch.ops.b12x.stage_interleaved_records.default.redispatch(
            keyset & torch._C._after_autograd_keyset,
            handle,
            peer_bases,
            table,
            end,
            tokens,
            slots,
            counts,
            out,
            first,
        )


_AUTOGRAD_LIB = torch.library.Library("b12x", "IMPL")
_AUTOGRAD_LIB.impl(
    "peer_record_gather",
    _gather_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "stage_interleaved_records",
    _stage_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)


def stage_interleaved_records(
    plan, peer_bases, table, end, tokens, slots, counts, out, *, first
):
    """Stage a visible prefix once if it fits in the caller's slab.

    Peer p owns logical tokens p, p+world, ... in pages addressed by table.
    For end <= capacity the first call populates rows [0,end); subsequent
    slices reuse those bytes. Otherwise every call populates its selection in
    row-major order, using the peer identified by each token and its physical
    slot. Invalid selections or missing pages read as zeros. The consumer uses
    counts to mask padding. Peer bases and ``out`` must be 4-byte aligned. The
    caller orders peer writes before staging and attention reads before reusing
    the slab.
    """
    if not isinstance(plan, Plan):
        raise TypeError("interleaved record staging requires a Plan")
    if type(first) is not bool:
        raise TypeError("first must identify the first selection slice")
    _stage_interleaved_records(
        plan.handle, peer_bases, table, end, tokens, slots, counts, out, first
    )
    return out


@dataclass(frozen=True)
class Binding:
    plan: Plan

    def run(self, peer_bases, owners, physical_slots, counts, out):
        return gather(self.plan, peer_bases, owners, physical_slots, counts, out)

    __call__ = run


def bind(plan: Plan):
    if not isinstance(plan, Plan):
        raise TypeError("peer record gather bind requires a Plan")
    require_prepared(plan, "comm.peer_record_gather")
    return Binding(plan)


__all__ = [
    "PeerRecordGatherQuery",
    "plan",
    "bind",
    "gather",
    "is_supported",
    "InterleavedStageQuery",
    "plan_interleaved_stage",
    "stage_interleaved_records",
]
