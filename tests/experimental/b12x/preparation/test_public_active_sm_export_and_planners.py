"""Verify public b12x.preparation active-SM exports and planner SM-budget wiring."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import b12x.preparation as prep_api
from b12x._lib.compile_plan import ProgramKey
from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import device as device_utils


@dataclass(frozen=True)
class _FakeCudaTensor:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device = torch.device("cuda", 0)
    _ptr: int = 16

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return self._ptr

    def view(self, dtype: torch.dtype) -> "_FakeCudaTensor":
        return _FakeCudaTensor(self.shape, dtype, self.device, self._ptr)


def _patch_virtual_48sm_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose a 48-SM virtual CUDA device so limit_active_sm_count(40) differs from raw props."""
    props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        shared_memory_per_block_optin=101376,
    )
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def test_preparation_exports_get_active_sm_count_and_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """b12x.preparation lazily exports get_active_sm_count and limit_active_sm_count."""
    _patch_virtual_48sm_device(monkeypatch)

    assert "get_active_sm_count" in prep_api.__all__
    assert "limit_active_sm_count" in prep_api.__all__
    assert prep_api._LAZY_EXPORTS["get_active_sm_count"] == (
        ".._lib.utils.device",
        "get_active_sm_count",
    )
    assert prep_api._LAZY_EXPORTS["limit_active_sm_count"] == (
        ".._lib.utils.device",
        "limit_active_sm_count",
    )
    assert prep_api.get_active_sm_count is device_utils.get_active_sm_count
    assert prep_api.limit_active_sm_count is device_utils.limit_active_sm_count

    assert prep_api.get_active_sm_count(0) == 48
    with prep_api.limit_active_sm_count(40, device=0) as effective:
        assert effective == 40
        assert prep_api.get_active_sm_count(0) == 40
        assert prep_api.get_active_sm_count(torch.device("cuda", 0)) == 40
    assert prep_api.get_active_sm_count(0) == 48


def test_peer_record_gather_honors_active_sm_count_and_frozen_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """peer_record_gather computes runtime grid from get_active_sm_count without cache misses."""
    from b12x.comm.peer_record_gather import _kernel as gather_kernel
    from b12x.comm.peer_record_gather import _preparation as gather_prep

    _patch_virtual_48sm_device(monkeypatch)
    cache = PreparationProgramCache()

    warmup_grids: list[tuple[int, ...]] = []
    launch_grids: list[tuple[int, int, int]] = []

    class _FakeLauncher:
        def __getitem__(self, grid):
            launch_grids.append(grid)
            return lambda *args, **kwargs: None

    def _fake_warmup(*args, **kwargs):
        del args
        warmup_grids.append(tuple(kwargs["grid"]))
        launcher = _FakeLauncher()
        launcher.__b12x_programs__ = (ProgramKey("triton", "fake-gather"),)
        return launcher

    monkeypatch.setattr(gather_kernel._gather_records_words, "warmup", _fake_warmup)
    monkeypatch.setattr(gather_prep, "_validate", lambda *a, **kw: None)

    query = gather_prep.PeerRecordGatherQuery(
        rows=64, topk=32, world_size=4, peer_records=64, record_bytes=576
    )
    payload = gather_prep.TUNING.encode_query(query)
    with FakeTensorMode():
        args = (
            torch.empty((4,), dtype=torch.int64, device="cuda:0"),
            torch.empty((64, 32), dtype=torch.int32, device="cuda:0"),
            torch.empty((64, 32), dtype=torch.int32, device="cuda:0"),
            torch.empty((64,), dtype=torch.int32, device="cuda:0"),
            torch.empty((64, 32, 576), dtype=torch.uint8, device="cuda:0"),
        )

    try:
        with cache.activate():
            state = gather_prep.compile_gather(payload, 0)
            assert warmup_grids == [(192,)]

            with kernel_resolution_guard("capture"):
                with prep_api.limit_active_sm_count(40, device=0):
                    cached = gather_prep.compile_gather(payload, 0)
                    assert cached is state
                    assert len(warmup_grids) == 1
                    state.run(*args)
                state.run(*args)

        assert launch_grids == [(160, 1, 1), (192, 1, 1)]

        cache.clear()
        with cache.activate(), prep_api.limit_active_sm_count(40, device=0):
            gather_prep.compile_gather(payload, 0)
        assert warmup_grids == [(192,), (160,)]
    finally:
        cache.clear()


def test_interleaved_record_stage_honors_active_sm_count_and_frozen_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """interleaved_record_stage computes runtime grid from get_active_sm_count without cache misses."""
    from b12x.comm.peer_record_gather import _kernel as gather_kernel
    from b12x.comm.peer_record_gather import _stage as stage_mod

    _patch_virtual_48sm_device(monkeypatch)
    cache = PreparationProgramCache()

    warmup_grids: list[tuple[int, ...]] = []
    launch_grids: list[tuple[int, int, int]] = []

    class _FakeLauncher:
        def __getitem__(self, grid):
            launch_grids.append(grid)
            return lambda *args, **kwargs: None

    def _fake_warmup(*args, **kwargs):
        del args
        warmup_grids.append(tuple(kwargs["grid"]))
        launcher = _FakeLauncher()
        launcher.__b12x_programs__ = (ProgramKey("triton", "fake-stage"),)
        return launcher

    monkeypatch.setattr(gather_kernel._stage_interleaved, "warmup", _fake_warmup)

    query = stage_mod.InterleavedStageQuery(
        rows=64,
        topk=32,
        world_size=4,
        page_size=4,
        table_columns=64,
        peer_pages=64,
        capacity=2048,
        record_bytes=64,
    )
    payload = stage_mod.TUNING.encode_query(query)
    with FakeTensorMode():
        args = (
            torch.empty((4,), dtype=torch.int64, device="cuda:0"),
            torch.empty((64,), dtype=torch.int32, device="cuda:0"),
            torch.empty((1,), dtype=torch.int64, device="cuda:0"),
            torch.empty((64, 32), dtype=torch.int32, device="cuda:0"),
            torch.empty((64, 32), dtype=torch.int32, device="cuda:0"),
            torch.empty((64,), dtype=torch.int32, device="cuda:0"),
            torch.empty((2048, 64), dtype=torch.uint8, device="cuda:0"),
            True,
        )

    try:
        with cache.activate():
            state = stage_mod.compile_stage(payload, 8, 0)
            assert warmup_grids == [(192,)]

            with kernel_resolution_guard("capture"):
                with prep_api.limit_active_sm_count(40, device=0):
                    cached = stage_mod.compile_stage(payload, 8, 0)
                    assert cached is state
                    assert len(warmup_grids) == 1
                    state.run(*args)
                state.run(*args)

        assert launch_grids == [(160, 1, 1), (192, 1, 1)]

        cache.clear()
        with cache.activate(), prep_api.limit_active_sm_count(40, device=0):
            stage_mod.compile_stage(payload, 8, 0)
        assert warmup_grids == [(192,), (160,)]
    finally:
        cache.clear()


def test_situ_moe_make_plan_uses_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """situ_moe.make_plan populates SituMoeQuery.sm_count from get_active_sm_count."""
    from b12x.moe.situ_moe import _preparation as situ_prep
    from b12x.moe.situ_moe.api import Caps

    _patch_virtual_48sm_device(monkeypatch)

    caps = Caps(
        weight_format="nvfp4",
        hidden=1024,
        intermediate=512,
        num_experts=8,
        top_k=2,
        max_tokens=16,
        device=torch.device("cuda", 0),
    )

    uncapped_plan = situ_prep.make_plan(caps)
    assert uncapped_plan.query.sm_count == 48

    with prep_api.limit_active_sm_count(40, device=0):
        capped_plan = situ_prep.make_plan(caps)
    assert capped_plan.query.sm_count == 40


def test_trellismx_smallm_compile_and_plan_use_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile_smallm_programs and TrellisMxSmallM.plan pass active SM count to W4A16 helpers."""
    from b12x.moe._shared.kernels import trellismx_boundary_fused, trellismx_smallm
    from b12x.moe._shared.kernels.w4a16 import prepare as w4a16_prepare
    from b12x.moe._shared.kernels.w4a16 import route_pack as w4a16_route_pack
    from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config
    from b12x.moe._shared.kernels.w4a16.kernel import fused_launch as w4a16_fused
    from b12x.moe._shared.kernels.w4a16.kernel import sum_launch as w4a16_sum

    _patch_virtual_48sm_device(monkeypatch)
    cache = PreparationProgramCache()

    compile_sms_seen: list[int] = []

    def _fake_compile_w4a16_fused_moe(**kwargs):
        compile_sms_seen.append(int(kwargs["sms"]))
        size_m = kwargs["size_m"]
        return SimpleNamespace(
            fc1_tile_k=64,
            fc1_tile_n=128,
            fc2_tile_k=64,
            fc2_tile_n=128,
            trellis_direct_lut=False,
            __b12x_programs__=(ProgramKey("cute", f"fake-fused-{size_m}"),),
        )

    def _fake_compile_w4a16_topk_sum(**kwargs):
        dtype = kwargs["route_ids_dtype"]
        return SimpleNamespace(
            __b12x_programs__=(ProgramKey("cute", f"fake-sum-{dtype}"),)
        )

    monkeypatch.setattr(
        w4a16_fused, "compile_w4a16_fused_moe", _fake_compile_w4a16_fused_moe
    )
    monkeypatch.setattr(
        w4a16_sum, "compile_w4a16_topk_sum", _fake_compile_w4a16_topk_sum
    )
    monkeypatch.setattr(
        w4a16_route_pack,
        "compile_w4a16_route_pack_launches",
        lambda **kw: SimpleNamespace(
            carriers=lambda: (
                SimpleNamespace(__b12x_programs__=(ProgramKey("cute", "fake-rp"),)),
            )
        ),
    )
    monkeypatch.setattr(
        trellismx_smallm,
        "_compile_smallm_boundary",
        lambda hidden, m, device: SimpleNamespace(
            __b12x_programs__=(ProgramKey("cute", f"fake-boundary-{m}"),)
        ),
    )

    compile_kwargs = dict(
        hidden_size=64,
        intermediate_size=32,
        num_experts=4,
        top_k=2,
        bits=4,
        device=torch.device("cuda", 0),
        max_tokens=2,
    )
    try:
        with cache.activate():
            uncapped_programs = trellismx_smallm.compile_smallm_programs(
                **compile_kwargs
            )
            assert compile_sms_seen == [48, 48, 48]

            # Re-querying under frozen capture hits @program_cache even when SM limit changes.
            with kernel_resolution_guard("capture"):
                with prep_api.limit_active_sm_count(40, device=0):
                    assert (
                        trellismx_smallm.compile_smallm_programs(**compile_kwargs)
                        is uncapped_programs
                    )
            assert len(compile_sms_seen) == 3

        cache.clear()
        compile_sms_seen.clear()
        with cache.activate(), prep_api.limit_active_sm_count(40, device=0):
            capped_programs = trellismx_smallm.compile_smallm_programs(**compile_kwargs)
        assert compile_sms_seen == [40, 40, 40]
    finally:
        cache.clear()

    layout_sms_seen: list[int] = []

    @dataclass
    class _FakeTrellis:
        intermediate_hadamard: bool = False
        intermediate_rotations: object = None

    @dataclass
    class _FakePrepared:
        trellis: _FakeTrellis
        weight_layout: str = trellismx_smallm._ARM_WEIGHT_LAYOUT
        is_gated: bool = True
        intermediate_rotations: object = None

    monkeypatch.setattr(
        trellismx_smallm,
        "_boundary_vectors",
        lambda *a, **kw: (
            torch.ones(64, dtype=torch.float32),
            torch.ones(64, dtype=torch.float32),
            torch.ones((4, 3 * 32), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        trellismx_smallm,
        "compile_smallm_programs",
        lambda **kw: capped_programs,
    )
    monkeypatch.setattr(
        w4a16_config, "_trellis256_execution_lut", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        w4a16_prepare,
        "prepare_trellis256_moe_weights",
        lambda **kw: _FakePrepared(trellis=_FakeTrellis()),
    )
    monkeypatch.setattr(
        trellismx_smallm,
        "smallm_scratch_layout",
        lambda **kw: (
            layout_sms_seen.append(int(kw["sms"])),
            SimpleNamespace(nbytes=4096),
        )[1],
    )
    monkeypatch.setattr(
        trellismx_boundary_fused,
        "TrellisMxFusedBoundary",
        lambda hidden, mode="fp16": SimpleNamespace(hidden=hidden, mode=mode),
    )

    fake_experts = SimpleNamespace(
        _impl=SimpleNamespace(
            source_format="trellismx",
            representation=None,
            hidden_size=64,
            intermediate_size=32,
            num_experts=4,
            plan=SimpleNamespace(trellis_bits=4),
            w1_fp4=SimpleNamespace(device=torch.device("cuda", 0)),
            w2_fp4=None,
            w1_blockscale=None,
            w2_blockscale=None,
        )
    )

    trellismx_smallm.TrellisMxSmallM.plan(fake_experts, max_tokens=2, top_k=2)
    with prep_api.limit_active_sm_count(40, device=0):
        trellismx_smallm.TrellisMxSmallM.plan(fake_experts, max_tokens=2, top_k=2)

    assert layout_sms_seen == [48, 40]


def test_fused_moe_and_trellismx_smallm_scratch_layout_match_under_active_sm_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fused_moe._impl._smallm_scratch_layout and TrellisMxSmallM.plan produce identical layouts."""
    from b12x.moe._shared.kernels import trellismx_boundary_fused, trellismx_smallm
    from b12x.moe._shared.kernels.w4a16 import prepare as w4a16_prepare
    from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config
    from b12x.moe.fused_moe import _impl as fused_impl

    _patch_virtual_48sm_device(monkeypatch)

    hidden = 4096
    intermediate = 512
    num_experts = 288
    top_k = 8
    max_tokens = 16
    device = torch.device("cuda", 0)

    @dataclass
    class _FakeTrellis:
        intermediate_hadamard: bool = False
        intermediate_rotations: object = None

    @dataclass
    class _FakePrepared:
        trellis: _FakeTrellis
        weight_layout: str = trellismx_smallm._ARM_WEIGHT_LAYOUT
        is_gated: bool = True
        intermediate_rotations: object = None

    fake_fused = SimpleNamespace(
        fc1_tile_k=64,
        fc1_tile_n=128,
        fc2_tile_k=64,
        fc2_tile_n=128,
        trellis_direct_lut=False,
        __b12x_programs__=(ProgramKey("cute", "fake-fused"),),
    )
    fake_programs = SimpleNamespace(
        block_size_m=8,
        fused={max_tokens: fake_fused},
        boundary={max_tokens: SimpleNamespace()},
        route_pack=SimpleNamespace(),
        __b12x_programs__=(ProgramKey("cute", "fake-programs"),),
    )

    monkeypatch.setattr(
        trellismx_smallm,
        "_boundary_vectors",
        lambda *a, **kw: (
            torch.ones(hidden, dtype=torch.float32),
            torch.ones(hidden, dtype=torch.float32),
            torch.ones((num_experts, 3 * intermediate), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        trellismx_smallm, "compile_smallm_programs", lambda **kw: fake_programs
    )
    monkeypatch.setattr(
        w4a16_config, "_trellis256_execution_lut", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        w4a16_prepare,
        "prepare_trellis256_moe_weights",
        lambda **kw: _FakePrepared(trellis=_FakeTrellis()),
    )
    monkeypatch.setattr(
        trellismx_boundary_fused,
        "TrellisMxFusedBoundary",
        lambda h, mode="fp16": SimpleNamespace(hidden=h, mode=mode),
    )

    fake_experts = SimpleNamespace(
        _impl=SimpleNamespace(
            source_format="trellismx",
            representation=None,
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_experts=num_experts,
            plan=SimpleNamespace(trellis_bits=4),
            w1_fp4=SimpleNamespace(device=device),
            w2_fp4=None,
            w1_blockscale=None,
            w2_blockscale=None,
        )
    )

    arena_layout_48 = fused_impl._smallm_scratch_layout(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=num_experts,
        top_k=top_k,
        max_tokens=max_tokens,
        device=device,
    )
    plan_48 = trellismx_smallm.TrellisMxSmallM.plan(
        fake_experts, max_tokens=max_tokens, top_k=top_k
    )
    assert arena_layout_48 == plan_48.layout

    with prep_api.limit_active_sm_count(40, device=0):
        arena_layout_40 = fused_impl._smallm_scratch_layout(
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_experts=num_experts,
            top_k=top_k,
            max_tokens=max_tokens,
            device=device,
        )
        plan_40 = trellismx_smallm.TrellisMxSmallM.plan(
            fake_experts, max_tokens=max_tokens, top_k=top_k
        )

    assert arena_layout_40 == plan_40.layout
    assert arena_layout_40 != arena_layout_48
    assert arena_layout_40.nbytes < arena_layout_48.nbytes


def test_x4t_scales_decode_uses_active_sm_count_and_frozen_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """decode_x4t_scales caps base and scatter grids from get_active_sm_count under frozen capture."""
    from b12x._lib.quant import x4t_scales

    _patch_virtual_48sm_device(monkeypatch)

    base_grids: list[int] = []
    scatter_grids: list[int] = []

    def _fake_base(*args):
        base_grids.append(int(args[5]))

    def _fake_scatter(*args):
        scatter_grids.append(int(args[7]))

    monkeypatch.setattr(x4t_scales, "_compiled_x4t_base", lambda *a: _fake_base)
    monkeypatch.setattr(x4t_scales, "_compiled_x4t_scatter", lambda *a: _fake_scatter)
    monkeypatch.setattr(x4t_scales, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(x4t_scales, "current_cuda_stream", lambda: 0)

    num_experts = 256
    rows = 128
    columns = 8
    tile_count = rows // x4t_scales.X4T_TILE_ROWS
    tile_bytes = x4t_scales.X4T_TILE_ROWS * (1 + (columns + 7) // 8)
    batch = x4t_scales.X4TScaleBatch(
        fixed=_FakeCudaTensor((num_experts, tile_count, tile_bytes), torch.uint8),
        exceptions=_FakeCudaTensor((4,), torch.uint32),
        exception_offsets=_FakeCudaTensor((num_experts + 1,), torch.int64),
        rows=rows,
        columns=columns,
    )
    expert_ids = _FakeCudaTensor((num_experts,), torch.int32)
    output = _FakeCudaTensor((num_experts, rows, columns), torch.uint8)

    with kernel_resolution_guard("capture"):
        x4t_scales.decode_x4t_scales(batch, expert_ids, output)
        with prep_api.limit_active_sm_count(40, device=0):
            x4t_scales.decode_x4t_scales(batch, expert_ids, output)

    assert base_grids == [192, 160]
    assert scatter_grids == [192, 160]


def test_dense_mla_scratch_layout_honors_public_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dense_mla._scratch passes public limit_active_sm_count cap into choose_num_splits."""
    from b12x.attention.dense_mla import _scratch as dense_mla_scratch

    _patch_virtual_48sm_device(monkeypatch)

    seen_sms: list[int] = []

    def _spy_choose_num_splits(**kwargs):
        seen_sms.append(int(kwargs["sm_count"]))
        return 1

    monkeypatch.setattr(dense_mla_scratch, "choose_num_splits", _spy_choose_num_splits)

    caps = dense_mla_scratch.Caps(
        mode="decode",
        max_batch=1,
        max_total_q=1,
        max_cache_tokens=4096,
        page_size=64,
        max_page_table_width=64,
        num_cache_pages=64,
        num_q_heads=128,
        kv_dtype=torch.bfloat16,
        q_dtype=torch.bfloat16,
        device=torch.device("cuda", 0),
    )

    dense_mla_scratch._dense_mla_scratch_layout(caps)
    with prep_api.limit_active_sm_count(40, device=0):
        dense_mla_scratch._dense_mla_scratch_layout(caps)

    assert seen_sms == [48, 40]


def test_cuda_smoke_public_limit_active_sm_count_and_planners() -> None:
    """Live CUDA smoke check for public limit_active_sm_count and updated runtime paths."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for live active-SM smoke test")

    from b12x._lib.quant.x4t_scales import decode_x4t_scales, make_x4t_scale_batch
    from b12x.comm.peer_record_gather import _preparation as gather_prep
    from b12x.comm.peer_record_gather import _stage as stage_mod
    from b12x.moe.situ_moe import _preparation as situ_prep
    from b12x.moe.situ_moe.api import Caps as SituCaps

    device = torch.device("cuda", 0)
    full_sms = int(prep_api.get_num_sm(device))
    assert prep_api.get_active_sm_count(device) == full_sms
    capped_sms = min(40, full_sms - 1) if full_sms > 1 else 1

    gather_query = gather_prep.PeerRecordGatherQuery(
        rows=2, topk=8, world_size=2, peer_records=8, record_bytes=64
    )
    gather_state = gather_prep.compile_gather(
        gather_prep.TUNING.encode_query(gather_query), 0
    )
    src = torch.arange(2 * 8 * 64, device=device, dtype=torch.int64).to(torch.uint8)
    src = src.view(2, 8, 64).contiguous()
    peer_bases = torch.tensor(
        [src[0].data_ptr(), src[1].data_ptr()], dtype=torch.int64, device=device
    )
    owners = torch.tensor(
        [[0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0]],
        dtype=torch.int32,
        device=device,
    )
    slots = torch.arange(8, dtype=torch.int32, device=device).unsqueeze(0).repeat(2, 1)
    counts = torch.tensor([8, 4], dtype=torch.int32, device=device)
    gather_out = torch.empty((2, 8, 64), dtype=torch.uint8, device=device)

    stage_query = stage_mod.InterleavedStageQuery(
        rows=2,
        topk=4,
        world_size=2,
        page_size=4,
        table_columns=2,
        peer_pages=2,
        capacity=8,
        record_bytes=64,
    )
    stage_state = stage_mod.compile_stage(
        stage_mod.TUNING.encode_query(stage_query), 4, 0
    )
    table = torch.tensor([0, 1], dtype=torch.int32, device=device)
    end = torch.tensor([6], dtype=torch.int64, device=device)
    tokens = torch.zeros((2, 4), dtype=torch.int32, device=device)
    stage_slots = torch.zeros((2, 4), dtype=torch.int32, device=device)
    stage_counts = torch.tensor([4, 4], dtype=torch.int32, device=device)
    stage_out = torch.zeros((8, 64), dtype=torch.uint8, device=device)

    rows, cols = 64, 8
    tile_bytes = 16 * (1 + (cols + 7) // 8)
    fixed_cpu = torch.full((2, rows // 16, tile_bytes), 72, dtype=torch.uint8)
    fixed_cpu[:, :, 16:] = 0
    exc_cpu = [torch.empty((0,), dtype=torch.uint32) for _ in range(2)]
    x4t_batch = make_x4t_scale_batch(
        [fixed_cpu[0], fixed_cpu[1]],
        exc_cpu,
        rows=rows,
        columns=cols,
        device=device,
    )
    expert_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    x4t_out = torch.empty((2, rows, cols), dtype=torch.uint8, device=device)
    decode_x4t_scales(x4t_batch, expert_ids, x4t_out)

    with prep_api.limit_active_sm_count(capped_sms, device=device):
        assert prep_api.get_active_sm_count(device) == capped_sms

        situ_plan = situ_prep.make_plan(
            SituCaps(
                weight_format="nvfp4",
                hidden=1024,
                intermediate=512,
                num_experts=8,
                top_k=2,
                max_tokens=16,
                device=device,
            )
        )
        assert situ_plan.query.sm_count == capped_sms

        with kernel_resolution_guard("capture"):
            gather_state.run(peer_bases, owners, slots, counts, gather_out)
            stage_state.run(
                peer_bases,
                table,
                end,
                tokens,
                stage_slots,
                stage_counts,
                stage_out,
                True,
            )
            x4t_out.zero_()
            decode_x4t_scales(x4t_batch, expert_ids, x4t_out)

        torch.cuda.synchronize(device)
        assert torch.equal(gather_out[0, 0], src[0, 0])
        assert torch.equal(gather_out[1, 3], src[0, 3])
        assert torch.all(gather_out[1, 4:] == 0)
        assert torch.equal(stage_out[0], src[0, 0])
        assert torch.equal(stage_out[1], src[1, 0])
        assert torch.all(x4t_out == 72)

    assert prep_api.get_active_sm_count(device) == full_sms
