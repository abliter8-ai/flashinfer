"""Prepare reusable storage for attention over token-interleaved peer pages."""

from dataclasses import asdict, dataclass, fields

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import Knob, MemoryRequirements, Plan, TuningContract

from ._preparation import (
    _as_word_view,
    _check_alias_contract,
    _check_autograd_contract,
    _need,
    _resolve_cuda_ordinal,
    _validate_plan_device,
)


@dataclass(frozen=True, kw_only=True)
class InterleavedStageQuery:
    """Row slots address one peer. Token IDs address the shared logical sequence."""

    rows: int
    topk: int
    world_size: int
    page_size: int
    table_columns: int
    peer_pages: int
    capacity: int
    record_bytes: int

    def __post_init__(self):
        if any(type(x) is not int or not 0 < x < 2**31 for x in asdict(self).values()):
            raise ValueError(
                "interleaved staging dimensions must be positive int32 values"
            )
        if self.record_bytes % 4 or self.record_bytes > 4096:
            raise ValueError(
                "staged records must be word-aligned and at most 4096 bytes wide"
            )
        if (
            self.capacity < self.rows * self.topk
            or self.page_size * self.peer_pages >= 2**31
        ):
            raise ValueError(
                "the slab must fit a selection and peer slots must fit int32"
            )


@dataclass(frozen=True)
class _Config:
    records_per_block: int


def _validate_query(query, device):
    if not isinstance(query, InterleavedStageQuery):
        raise TypeError("expected an InterleavedStageQuery")


def _validate_config(query, config, device):
    if (
        not isinstance(config, _Config)
        or type(config.records_per_block) is not int
        or config.records_per_block not in (4, 8, 16)
    ):
        raise ValueError("invalid interleaved staging block geometry")


TUNING = TuningContract(
    component_id="comm.interleaved_record_stage",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(InterleavedStageQuery)),
    config_fields=frozenset({"records_per_block"}),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: _Config(**dict(payload)),
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=lambda query, device: _Config(8),
    knobs=(Knob(name="records_per_block", values=(4, 8, 16)),),
)


def _validate_stage(
    q,
    device,
    peers,
    table,
    end,
    tokens,
    slots,
    counts,
    out,
    first,
    *,
    fake: bool = False,
):
    _check_autograd_contract(
        mutable=(("out", out),),
        read_only=(
            ("peers", peers),
            ("table", table),
            ("end", end),
            ("tokens", tokens),
            ("slots", slots),
            ("counts", counts),
        ),
        op_name="interleaved record staging",
    )
    if q is None:
        for name, tensor, rank in (
            ("peers", peers, 1),
            ("table", table, 1),
            ("tokens", tokens, 2),
            ("out", out, 2),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tensor.ndim != rank:
                raise ValueError(f"{name} must be rank-{rank}")
        world_size = peers.shape[0]
        table_columns = table.shape[0]
        rows, topk = tokens.shape
        capacity, record_bytes = out.shape
    else:
        world_size = q.world_size
        table_columns = q.table_columns
        rows = q.rows
        topk = q.topk
        capacity = q.capacity
        record_bytes = q.record_bytes
    _need("peers", peers, (world_size,), (torch.int64,), device, fake=fake)
    _need("table", table, (table_columns,), (torch.int32,), device, fake=fake)
    _need("end", end, (1,), (torch.int64,), device, fake=fake)
    for name, tensor in (("tokens", tokens), ("slots", slots)):
        _need(name, tensor, (rows, topk), (torch.int32,), device, fake=fake)
    _need("counts", counts, (rows,), (torch.int32,), device, fake=fake)
    _need(
        "out",
        out,
        (capacity, record_bytes),
        (torch.uint8, torch.float8_e4m3fn),
        device,
        align_bytes=4,
        fake=fake,
    )
    _check_alias_contract(
        mutable=(("out", out),),
        read_only=(
            ("peers", peers),
            ("table", table),
            ("end", end),
            ("tokens", tokens),
            ("slots", slots),
            ("counts", counts),
        ),
        fake=fake,
    )
    if type(first) is not bool:
        raise TypeError("first must identify the first selection slice")


@dataclass(frozen=True)
class _State:
    query: InterleavedStageQuery
    device: torch.device
    launch: object
    layout: tuple
    tile: int = 8

    def run(self, peers, table, end, tokens, slots, counts, out, first):
        q = self.query
        _validate_stage(
            q,
            self.device,
            peers,
            table,
            end,
            tokens,
            slots,
            counts,
            out,
            first,
        )
        from b12x._lib.utils.device import get_active_sm_count

        with torch.cuda.device(self.device):
            waves = int(get_active_sm_count(self.device))
            grid = min((q.capacity + self.tile - 1) // self.tile, 4 * waves)
            self.launch[(grid, 1, 1)](
                peers,
                table,
                end,
                tokens,
                slots,
                counts,
                _as_word_view(out),
                int(first),
                *self.layout,
            )
        return out


@program_cache(scope="preparation")
def compile_stage(payload, tile, ordinal):
    import triton

    from ._kernel import _stage_interleaved

    if type(tile) is not int or tile not in (4, 8, 16):
        raise ValueError("invalid interleaved staging block geometry")
    ordinal = _resolve_cuda_ordinal(ordinal)
    q = InterleavedStageQuery(**dict(payload))
    from b12x._lib.utils.device import get_active_sm_count

    with torch.cuda.device(ordinal):
        device = torch.device("cuda", ordinal)
        waves = int(get_active_sm_count(device))
        grid = min(triton.cdiv(q.capacity, tile), 4 * waves)
        words = q.record_bytes // 4
        layout = (
            q.rows,
            q.topk,
            q.world_size,
            q.page_size,
            q.table_columns,
            q.peer_pages,
            q.capacity,
            words,
            tile,
            triton.next_power_of_2(words),
        )
        launch = _stage_interleaved.warmup(
            torch.int64,
            torch.int32,
            torch.int64,
            torch.int32,
            torch.int32,
            torch.int32,
            torch.int32,
            2,
            *layout,
            grid=(grid,),
            num_warps=4,
        )
    return attach_programs(_State(q, device, launch, layout, tile), launch)


def plan_interleaved_stage(query, *, device, override=None):
    if not isinstance(query, InterleavedStageQuery):
        raise TypeError("expected an InterleavedStageQuery")
    target_device = _validate_plan_device(device, "interleaved record staging")

    def materialize(selection, detected):
        ordinal = _resolve_cuda_ordinal(getattr(detected, "ordinal", None))
        if target_device.index is not None and target_device.index != ordinal:
            raise ValueError(
                f"detected CUDA ordinal {ordinal} does not match plan device {target_device}"
            )
        state = compile_stage(
            TUNING.encode_query(query),
            selection.config.records_per_block,
            ordinal,
        )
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
                "b12x.comm.peer_record_gather._stage:compile_stage",
                TUNING.encode_query(query),
                config.records_per_block,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )
