"""Contract and CUDA checks for cross-architecture compressed MLA single-pass racing and active-SM planning."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.attention import compressed_sparse_mla as mla
from b12x.attention._shared.mla.compressed_api import (
    _should_use_sm121_single_pass_decode,
    _supports_single_pass_decode,
)
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_compressed_sparse_mla_kv_cache_reference,
    pack_deepseek_v41_cache_reference,
)
from b12x.attention.compressed_sparse_mla._tuning import (
    SparseMlaConfig,
    TUNING,
    _decode_single_pass_supported,
    contract_for_query,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.device import detect_device

from tests.experimental.b12x.conftest import require_b12x

SM120_GC48 = DeviceIdentity("nvidia", (12, 0), 48, "SM120 Green Context 48-SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40-SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44-SM")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48-SM")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")

ALL_SM12X_DEVICES = (
    SM120_GC48,
    SM120_170,
    SM120_188,
    SM121_40,
    SM121_44,
    SM121_48,
)
ALL_DEVICES = (*ALL_SM12X_DEVICES, SM103_148, None)


def _decode_query(
    *,
    heads: int,
    rows: int,
    swa_width: int = 128,
    indexed_width: int = 512,
    cache_format: str = "deepseek_v41",
    compute_mode: str = "auto",
    effort: AutotuneEffort = AutotuneEffort.DEFAULT,
):
    q = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    swa_stride = 64 * (528 if cache_format == "deepseek_v41" else 584)
    idx_stride = 64 * (288 if cache_format == "deepseek_v41" else 584)
    swa = torch.empty((2, swa_stride), dtype=torch.uint8)
    idx = torch.empty((8, idx_stride), dtype=torch.uint8) if indexed_width > 0 else None
    caps = mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=64,
        indexed_page_size=64 if indexed_width > 0 else None,
        max_page_table_width=8
        if (indexed_width > 0 and cache_format == "deepseek_v41")
        else 0,
        cache_format=cache_format,
        mode="decode",
        compute_mode=compute_mode,
    )
    inv = mla.invocation_from_tensors(
        q=q, swa_k_cache=swa, indexed_k_cache=idx, out=torch.empty_like(q)
    )
    plan = mla.plan(caps, invocation=inv)
    return replace(plan.query, autotune_effort=effort)


def test_candidate_contract_version_bumped_for_sm120_single_pass_racing() -> None:
    assert TUNING.candidate_contract_version == 10


@pytest.mark.parametrize("device", ALL_SM12X_DEVICES)
@pytest.mark.parametrize(
    ("cache_format", "compute_mode", "heads", "rows", "swa_width", "indexed_width"),
    [
        ("deepseek_v41", "auto", 64, 16, 128, 512),
        ("deepseek_v41", "bf16", 64, 4, 128, 512),
        ("deepseek_v41", "auto", 24, 32, 128, 512),
        ("deepseek_v41", "auto", 32, 16, 512, 0),
        ("deepseek_v41", "auto", 128, 8, 128, 2048),
        ("deepseek_v4", "auto", 64, 16, 128, 512),
        ("deepseek_v4", "auto", 32, 8, 1024, 0),
    ],
)
def test_sm12x_devices_race_single_pass_while_preserving_effort_off_defaults(
    device: DeviceIdentity,
    cache_format: str,
    compute_mode: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
) -> None:
    query = _decode_query(
        heads=heads,
        rows=rows,
        swa_width=swa_width,
        indexed_width=indexed_width,
        cache_format=cache_format,
        compute_mode=compute_mode,
    )
    contract = contract_for_query(query)
    assert _decode_single_pass_supported(query, device) is True
    assert (
        _supports_single_pass_decode(
            rows=rows,
            heads=heads,
            swa_width=swa_width,
            indexed_width=indexed_width,
            swa_page_size=64,
            indexed_page_size=64 if indexed_width > 0 else None,
            compute_capability=device.compute_capability,
            cache_format=cache_format,
            indexed_cache_present=indexed_width > 0,
        )
        is True
    )

    expected_default_sp = _should_use_sm121_single_pass_decode(
        rows=rows,
        heads=heads,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=64,
        indexed_page_size=64 if indexed_width > 0 else None,
        compute_capability=device.compute_capability,
        cache_format=cache_format,
        indexed_cache_present=indexed_width > 0,
    )
    if device.compute_capability == (12, 0):
        assert expected_default_sp is False

    previous: set[SparseMlaConfig] = set()
    for effort in AutotuneEffort:
        q_eff = replace(query, autotune_effort=effort)
        default = contract.default_config(q_eff, device)
        assert default.single_pass is expected_default_sp
        configs = {cfg for _, cfg in contract.choices(q_eff, device)}
        assert default in configs
        assert previous <= configs
        for cfg in configs:
            contract.validate_config(q_eff, cfg, device)
        if effort is AutotuneEffort.OFF:
            assert configs == {default}
        else:
            assert {cfg.single_pass for cfg in configs} == {False, True}
        previous = configs


@pytest.mark.parametrize("device", ALL_DEVICES)
@pytest.mark.parametrize("cache_format", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("heads,rows", [(16, 4), (24, 16), (64, 16), (128, 4)])
def test_validate_and_default_in_choices_across_all_devices_and_none(
    device: DeviceIdentity | None,
    cache_format: str,
    heads: int,
    rows: int,
) -> None:
    query = _decode_query(
        heads=heads,
        rows=rows,
        swa_width=128,
        indexed_width=512,
        cache_format=cache_format,
    )
    contract = contract_for_query(query)
    is_sm12x = device is not None and device.compute_capability >= (12, 0)
    assert _decode_single_pass_supported(query, device) is is_sm12x

    for effort in AutotuneEffort:
        q_eff = replace(query, autotune_effort=effort)
        default = contract.default_config(q_eff, device)
        choices = {cfg for _, cfg in contract.choices(q_eff, device)}
        assert default in choices
        for cfg in choices:
            contract.validate_config(q_eff, cfg, device)
        if device is None or device.compute_capability != (12, 1):
            assert default.single_pass is False
        if effort is AutotuneEffort.OFF:
            assert choices == {default}
        elif is_sm12x:
            assert {cfg.single_pass for cfg in choices} == {False, True}
        else:
            assert {cfg.single_pass for cfg in choices} == {False}

    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16" if cache_format == "deepseek_v41" else "fp8",
        v41_heads_per_block=16,
    )
    if is_sm12x:
        contract.validate_config(query, sp_cfg, device)
    else:
        with pytest.raises(ValueError, match="does not match the declared query"):
            contract.validate_config(query, sp_cfg, device)


def test_compressed_sparse_mla_pdl_key_tracks_prefill_pdl_for_single_pass_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_compressed_sparse_mla_pdl_key includes B12X_MLA_PREFILL_PDL when single_pass=True on decode."""
    import b12x._lib.utils.pdl as pdl_utils
    from b12x.attention.compressed_sparse_mla._preparation import (
        _compressed_sparse_mla_pdl_key,
    )

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)
    monkeypatch.delenv("B12X_MLA_DECODE_PDL", raising=False)
    monkeypatch.delenv("B12X_MLA_MERGE_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    monkeypatch.setenv("B12X_MLA_PREFILL_PDL", "1")
    k_sp_on = _compressed_sparse_mla_pdl_key(
        {"mode": "decode"}, {"single_pass": True}, 0
    )
    k_split_on = _compressed_sparse_mla_pdl_key(
        {"mode": "decode"}, {"single_pass": False}, 0
    )
    k_none_on = _compressed_sparse_mla_pdl_key({"mode": "decode"}, None, 0)

    monkeypatch.setenv("B12X_MLA_PREFILL_PDL", "0")
    k_sp_off = _compressed_sparse_mla_pdl_key(
        {"mode": "decode"}, {"single_pass": True}, 0
    )
    k_split_off = _compressed_sparse_mla_pdl_key(
        {"mode": "decode"}, {"single_pass": False}, 0
    )
    k_none_off = _compressed_sparse_mla_pdl_key({"mode": "decode"}, None, 0)

    assert k_sp_on[3] is True
    assert k_sp_off[3] is False
    assert k_sp_on != k_sp_off
    assert k_split_on[3] is False and k_split_on == k_split_off
    assert k_none_on[3] is False and k_none_on == k_none_off


def test_cmla_lower_launch_uses_get_active_sm_count_when_sm_count_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_lower_launch queries get_active_sm_count instead of physical multi_processor_count."""
    from b12x.attention._shared.mla import kernel as mla_kernel
    from b12x.attention.compressed_sparse_mla import _preparation as prep_mod

    query = _decode_query(
        heads=64, rows=4, swa_width=128, indexed_width=512, cache_format="deepseek_v41"
    )
    config = TUNING.default_config(query, SM120_GC48)
    assert config.single_pass is False

    seen: dict[str, object] = {}

    class _StopAfterPrepare(RuntimeError):
        pass

    def _fail_device_props(*_args, **_kwargs):
        raise AssertionError("physical get_device_properties must not be queried")

    def _capture_prepare(*_args, **kwargs):
        seen["sm_count"] = kwargs["sm_count"]
        raise _StopAfterPrepare()

    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_device_props)
    monkeypatch.setattr(prep_mod, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(mla_kernel, "prepare_unified_decode_launch", _capture_prepare)

    with pytest.raises(_StopAfterPrepare):
        prep_mod._lower_launch(query, config, 0, sm_count=None)

    assert seen["sm_count"] == 48


def test_mla_kernel_unprepared_decode_uses_get_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_unified_decode without prepared launch queries get_active_sm_count."""
    from b12x.attention._shared.mla import kernel as mla_kernel

    seen: dict[str, object] = {}

    class _StopAfterSplitPlan(RuntimeError):
        pass

    def _fail_device_props(*_args, **_kwargs):
        raise AssertionError("physical get_device_properties must not be queried")

    def _capture_plan_splits(*_args, **kwargs):
        seen["sm_count"] = kwargs["sm_count"]
        raise _StopAfterSplitPlan()

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_device_props)
    monkeypatch.setattr(mla_kernel, "get_active_sm_count", lambda _dev: 44)
    monkeypatch.setattr(mla_kernel, "plan_unified_decode_splits", _capture_plan_splits)

    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        q = torch.empty((4, 64, 512), dtype=torch.bfloat16, device=dev)
        swa_k = torch.empty((4, 64, 584), dtype=torch.uint8, device=dev)
        swa_idx = torch.empty((4, 128), dtype=torch.int32, device=dev)
        swa_len = torch.empty((4,), dtype=torch.int32, device=dev)
        ws = SimpleNamespace(max_chunks_per_row=16)

        with pytest.raises(_StopAfterSplitPlan):
            mla_kernel.run_unified_decode(
                q_all=q,
                swa_k_cache=swa_k,
                swa_indices=swa_idx,
                swa_topk_lengths=swa_len,
                workspace=ws,
                sm_scale=512**-0.5,
                swa_page_size=64,
                prepared=None,
            )

    assert seen["sm_count"] == 44


def test_h24_decode_uses_get_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_h24_decode queries get_active_sm_count instead of physical multi_processor_count."""
    from b12x.attention._shared.mla import h24_decode as h24_mod
    from b12x.attention._shared.mla import kernel as mla_kernel

    seen: dict[str, object] = {}

    class _StopAfterSplitPlan(RuntimeError):
        pass

    def _fail_device_props(*_args, **_kwargs):
        raise AssertionError("physical get_device_properties must not be queried")

    def _capture_plan_splits(*_args, **kwargs):
        seen["sm_count"] = kwargs["sm_count"]
        raise _StopAfterSplitPlan()

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_device_props)
    monkeypatch.setattr(h24_mod, "get_active_sm_count", lambda _dev: 40)
    monkeypatch.setattr(mla_kernel, "plan_unified_decode_splits", _capture_plan_splits)

    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        q = torch.empty((4, 24, 512), dtype=torch.bfloat16, device=dev)
        swa_k = torch.empty((4, 64 * 528), dtype=torch.uint8, device=dev)
        swa_idx = torch.empty((4, 128), dtype=torch.int32, device=dev)
        swa_len = torch.empty((4,), dtype=torch.int32, device=dev)

        with pytest.raises(_StopAfterSplitPlan):
            h24_mod.run_h24_decode(
                q=q,
                swa_k_cache=swa_k,
                swa_indices=swa_idx,
                swa_topk_lengths=swa_len,
                sm_scale=512**-0.5,
            )

    assert seen["sm_count"] == 40


def test_dense_mla_scratch_layout_uses_get_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_dense_mla_scratch_layout passes get_active_sm_count to choose_num_splits."""
    from b12x.attention.dense_mla import _scratch as scratch_mod

    props = SimpleNamespace(
        multi_processor_count=188,
        shared_memory_per_block_optin=228 * 1024,
    )
    seen: dict[str, object] = {}
    orig_choose = scratch_mod.choose_num_splits

    def _spy_choose_num_splits(*args, **kwargs):
        seen["sm_count"] = kwargs["sm_count"]
        return orig_choose(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    monkeypatch.setattr(scratch_mod, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(scratch_mod, "choose_num_splits", _spy_choose_num_splits)

    caps = scratch_mod.Caps(
        device=torch.device("cuda", 0),
        num_q_heads=128,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=8192,
        max_page_table_width=128,
        num_cache_pages=128,
        page_size=64,
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        mode="decode",
    )
    layout = scratch_mod._dense_mla_scratch_layout(caps)
    assert seen["sm_count"] == 48
    assert layout.num_splits == orig_choose(
        max_cache_tokens=8192,
        max_total_q=1,
        num_q_heads=128,
        query_tile=1,
        sm_count=48,
        budget=None,
    )


def _prepare_and_bind(session, plan, bind_args, run_args, output):
    def prepare_call(state):
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
        trial_out = torch.empty_like(output)
        binding = state.bind_for_preparation(scratch=scratch, **bind_args)
        return PreparedCall(
            run=lambda: state.run(binding, **run_args, out=trial_out),
            output=trial_out,
            owners=(scratch, binding),
        )

    session.prepare(
        (plan.request(name="cmla-cross-arch-single-pass", prepare_call=prepare_call),)
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
    return mla.bind(plan, scratch=scratch, **bind_args), scratch


@pytest.mark.parametrize(
    ("cache_format", "heads", "rows", "swa_width", "indexed_width"),
    [
        ("deepseek_v41", 64, 16, 128, 512),
        ("deepseek_v4", 64, 16, 128, 512),
    ],
)
@torch.inference_mode()
def test_sm12x_decode_single_pass_and_split_parity_and_cudagraph(
    cache_format: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
) -> None:
    """Verify both single_pass=True and single_pass=False decode match reference and replay via CUDAGraph."""
    device = require_b12x()
    identity = detect_device(device).identity
    page_size = 64
    num_swa_pages = max(4, swa_width // page_size + 2)
    num_idx_pages = max(4, indexed_width // page_size + 2)
    gen = torch.Generator(device=device).manual_seed(20261221 + heads + rows)

    if cache_format == "deepseek_v41":
        gs = torch.linspace(0.05, 0.5, 32, device=device).repeat_interleave(16)
        swa_kv = (
            torch.randn((num_swa_pages * page_size, 512), device=device, generator=gen)
            * gs
        ).bfloat16()
        swa_packed = pack_deepseek_v41_cache_reference(
            swa_kv, page_size=page_size, cache_kind="swa"
        )
        swa_cache = torch.zeros(
            (num_swa_pages + 1, swa_packed.shape[1]), device=device, dtype=torch.uint8
        )
        swa_cache[1:].copy_(swa_packed)

        idx_kv = (
            torch.randn((num_idx_pages * page_size, 512), device=device, generator=gen)
            * gs.flip(0)
        ).bfloat16()
        idx_packed = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=page_size, cache_kind="indexed"
        )
        idx_cache = torch.zeros(
            (num_idx_pages + 1, idx_packed.shape[1]), device=device, dtype=torch.uint8
        )
        idx_cache[1:].copy_(idx_packed)
        page_table = (
            torch.arange(1, num_idx_pages + 1, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
    else:
        swa_kv = (
            torch.randn((num_swa_pages * page_size, 448), device=device, generator=gen)
            * 0.2
        ).bfloat16()
        swa_kr = (
            torch.randn((num_swa_pages * page_size, 64), device=device, generator=gen)
            * 0.1
        ).bfloat16()
        swa_packed = pack_compressed_sparse_mla_kv_cache_reference(
            swa_kv, swa_kr, page_size=page_size
        )
        swa_cache = torch.zeros(
            (num_swa_pages + 1, swa_packed.shape[1]),
            device=device,
            dtype=swa_packed.dtype,
        )
        swa_cache[1:].copy_(swa_packed)

        idx_kv = (
            torch.randn((num_idx_pages * page_size, 448), device=device, generator=gen)
            * 0.2
        ).bfloat16()
        idx_kr = (
            torch.randn((num_idx_pages * page_size, 64), device=device, generator=gen)
            * 0.1
        ).bfloat16()
        idx_packed = pack_compressed_sparse_mla_kv_cache_reference(
            idx_kv, idx_kr, page_size=page_size
        )
        idx_cache = torch.zeros(
            (num_idx_pages + 1, idx_packed.shape[1]),
            device=device,
            dtype=idx_packed.dtype,
        )
        idx_cache[1:].copy_(idx_packed)
        page_table = None

    q = (
        torch.randn(
            (rows, heads, 512), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.15
    ).contiguous()
    swa_indices = (
        (torch.arange(swa_width, device=device, dtype=torch.int32) + page_size)
        .repeat(rows, 1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_width, dtype=torch.int32, device=device)
    swa_lengths[0] = 0
    swa_lengths[1] = 65
    idx_offset = 0 if cache_format == "deepseek_v41" else page_size
    idx_indices = (
        (torch.arange(indexed_width, device=device, dtype=torch.int32) + idx_offset)
        .repeat(rows, 1)
        .contiguous()
    )
    idx_lengths = torch.full((rows,), indexed_width, dtype=torch.int32, device=device)
    idx_lengths[0] = 0
    idx_lengths[1] = 65

    out_sp = torch.full_like(q, float("nan"))
    out_split = torch.full_like(q, float("nan"))
    out_graph = torch.full_like(q, float("nan"))
    caps = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        max_page_table_width=num_idx_pages if cache_format == "deepseek_v41" else 0,
        cache_format=cache_format,
        mode="decode",
        use_cuda_graph=True,
    )
    inv = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        out=out_sp,
    )
    base_plan = mla.plan(caps, invocation=inv)
    choices = [cfg for _, cfg in TUNING.choices(base_plan.query, identity)]
    target_mode = "bf16" if cache_format == "deepseek_v41" else "fp8"
    sp_cfg = next(
        cfg
        for cfg in choices
        if cfg.single_pass and cfg.v41_compute_mode == target_mode
    )
    split_cfg = next(
        cfg
        for cfg in choices
        if not cfg.single_pass and cfg.v41_compute_mode == target_mode
    )
    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=idx_indices,
        indexed_lengths=idx_lengths,
        indexed_page_table=page_table,
    )
    run_args = dict(
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        sm_scale=512**-0.5,
    )
    with PreparationSession(device=device, autotune=False, cache_dir=None) as session:
        sp_plan = mla.plan(caps, invocation=inv, override=sp_cfg)
        sp_binding, _sp_scratch = _prepare_and_bind(
            session, sp_plan, bind_args, run_args, out_sp
        )
        assert sp_plan.selection.config.single_pass is True
        mla.run(binding=sp_binding, **run_args, out=out_sp)
        torch.cuda.synchronize()

        split_plan = mla.plan(caps, invocation=inv, override=split_cfg)
        split_binding, _split_scratch = _prepare_and_bind(
            session, split_plan, bind_args, run_args, out_split
        )
        assert split_plan.selection.config.single_pass is False
        mla.run(binding=split_binding, **run_args, out=out_split)
        torch.cuda.synchronize()

        ref_extra_indices = (
            idx_indices + page_size if cache_format == "deepseek_v41" else idx_indices
        )
        ref_out = compressed_sparse_mla_reference(
            q=q,
            swa_k_cache=swa_cache,
            swa_indices=swa_indices,
            swa_topk_lengths=swa_lengths,
            sm_scale=512**-0.5,
            swa_page_size=page_size,
            extra_k_cache=idx_cache,
            extra_indices=ref_extra_indices,
            extra_topk_lengths=idx_lengths,
            extra_page_size=page_size,
            cache_format=cache_format,
        )
        assert torch.isfinite(out_sp).all()
        assert torch.isfinite(out_split).all()
        assert torch.equal(out_sp[0], torch.zeros_like(out_sp[0]))
        assert torch.equal(out_split[0], torch.zeros_like(out_split[0]))
        assert (out_sp - out_split).abs().max().item() < 2e-2
        assert (out_sp[1:].float() - ref_out[1:].float()).abs().max().item() < 3e-2
        assert (out_split[1:].float() - ref_out[1:].float()).abs().max().item() < 3e-2

        # CUDA graph capture and replay parity for both single-pass and split decode.
        out_split_graph = torch.full_like(q, float("nan"))
        for binding_case, expected_out, graph_out in (
            (sp_binding, out_sp, out_graph),
            (split_binding, out_split, out_split_graph),
        ):
            g = torch.cuda.CUDAGraph()
            mla.run(binding=binding_case, **run_args, out=graph_out)
            torch.cuda.synchronize()
            graph_out.fill_(float("nan"))
            with torch.cuda.graph(g):
                mla.run(binding=binding_case, **run_args, out=graph_out)
            try:
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(graph_out, expected_out)
            finally:
                g.reset()
