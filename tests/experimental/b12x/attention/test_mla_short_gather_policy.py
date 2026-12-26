"""Tests for SM-relative DSV4 TP2 short-gather decode policy on <=64-SM GPUs."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.utils.device import limit_active_sm_count
from b12x.attention import compressed_sparse_mla, sparse_mla
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_compressed_sparse_mla_kv_cache_reference,
)
from b12x.attention._shared.mla.decode_policy import (
    dsv4_h16_auto,
    dsv4_spark_short_gather_num_splits,
    wave_balanced_num_splits,
)
from b12x.attention._shared.mla.traits import ModelType
from b12x.attention.compressed_sparse_mla._tuning import TUNING as COMPRESSED_MLA_TUNING
from b12x.attention.sparse_mla._tuning import TUNING as SPARSE_MLA_TUNING
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
)
from b12x.preparation._efficiency import AutotuneEffort

from ..conftest import require_b12x

_SM_SCALE = 512**-0.5


@pytest.mark.parametrize("sm_count", (32, 37, 40, 44, 48, 64))
def test_dsv4_short_gather_num_chunks_2_is_sm_relative(sm_count: int) -> None:
    """For num_chunks=2 and H=32, promote to H16s1 iff H8 spills 1 wave and H16 fits 1 wave."""
    for rows in range(1, 40):
        h8_one_wave = rows * 4
        h16_one_wave = rows * 2
        h8_splits = wave_balanced_num_splits(
            num_chunks=2, per_token_head=h8_one_wave, sm_count=sm_count
        )
        use_h16 = dsv4_h16_auto(
            rows=rows,
            heads=32,
            num_chunks=2,
            h8_num_splits=h8_splits,
            sm_count=sm_count,
        )
        if h8_one_wave <= sm_count:
            assert not use_h16, f"sm={sm_count} rows={rows} should stay H8"
        elif h16_one_wave <= sm_count:
            assert use_h16, f"sm={sm_count} rows={rows} should promote to H16"
            assert (
                dsv4_spark_short_gather_num_splits(
                    rows=rows,
                    heads=32,
                    num_chunks=2,
                    sm_count=sm_count,
                    native_dsv4_h16=True,
                )
                == 1
            )
        else:
            assert (
                dsv4_spark_short_gather_num_splits(
                    rows=rows,
                    heads=32,
                    num_chunks=2,
                    sm_count=sm_count,
                    native_dsv4_h16=True,
                )
                is None
            )


@pytest.mark.parametrize("sm_count", (32, 40, 44, 48, 64))
@pytest.mark.parametrize("num_chunks", (4, 8, 10, 12))
def test_dsv4_short_gather_splits_stay_within_one_wave(
    sm_count: int, num_chunks: int
) -> None:
    """Short-gather H16 split selection stays in a single SM wave and is monotonic in rows."""
    prev_splits = num_chunks + 1
    for rows in range(1, sm_count // 2 + 1):
        splits = dsv4_spark_short_gather_num_splits(
            rows=rows,
            heads=32,
            num_chunks=num_chunks,
            sm_count=sm_count,
            native_dsv4_h16=True,
        )
        assert splits is not None
        assert 1 <= splits <= num_chunks
        assert rows * 2 * splits <= sm_count
        assert splits <= prev_splits
        prev_splits = splits

    assert (
        dsv4_spark_short_gather_num_splits(
            rows=sm_count // 2 + 1,
            heads=32,
            num_chunks=num_chunks,
            sm_count=sm_count,
            native_dsv4_h16=True,
        )
        is None
    )


def test_dsv4_short_gather_preserves_sm120_sm103_and_other_regimes() -> None:
    """SM counts > 64, deviceless plans, non-32 heads, and long gathers remain unchanged."""
    for sm_count in (None, 0, -1, 65, 84, 148, 170, 188):
        for num_chunks in (1, 2, 4, 8, 10, 12, 16, 32):
            assert (
                dsv4_spark_short_gather_num_splits(
                    rows=14,
                    heads=32,
                    num_chunks=num_chunks,
                    sm_count=sm_count,
                    native_dsv4_h16=True,
                )
                is None
            )
    for heads in (8, 16, 64, 128):
        assert (
            dsv4_spark_short_gather_num_splits(
                rows=14,
                heads=heads,
                num_chunks=10,
                sm_count=48,
                native_dsv4_h16=True,
            )
            is None
        )
    for num_chunks in (1, 3, 13, 16, 24, 32):
        assert (
            dsv4_spark_short_gather_num_splits(
                rows=14,
                heads=32,
                num_chunks=num_chunks,
                sm_count=48,
                native_dsv4_h16=True,
            )
            is None
        )
    assert (
        dsv4_spark_short_gather_num_splits(
            rows=14,
            heads=32,
            num_chunks=10,
            sm_count=48,
            native_dsv4_h16=False,
        )
        is None
    )


@pytest.mark.parametrize(
    ("cap", "sm_count"),
    [
        ((12, 1), 40),
        ((12, 1), 44),
        ((12, 1), 48),
        ((12, 0), 170),
        ((12, 0), 188),
        ((10, 3), 148),
    ],
)
@pytest.mark.parametrize("width", (128, 256, 512, 640, 768))
@pytest.mark.parametrize("rows", (6, 7, 9, 11, 14, 16, 20))
def test_sparse_mla_tuning_contract_includes_sm_relative_defaults(
    cap: tuple[int, int], sm_count: int, width: int, rows: int
) -> None:
    """Default configs stay valid and reachable across OFF/DEFAULT/AUDIT efforts."""
    dev_id = DeviceIdentity(
        vendor="nvidia",
        compute_capability=cap,
        sm_count=sm_count,
        product_name="mock",
    )
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=rows,
        max_width=width,
        softmax_scale=_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        model_type=int(ModelType.DSV4),
    )
    base_query = sparse_mla.plan(caps).query
    for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        q = replace(base_query, autotune_effort=effort)
        cfg = SPARSE_MLA_TUNING.default_config(q, dev_id)
        SPARSE_MLA_TUNING.validate_config(q, cfg, dev_id)
        choices = [choice for _, choice in SPARSE_MLA_TUNING.choices(q, dev_id)]
        if effort == AutotuneEffort.OFF:
            assert choices == [cfg]
        else:
            assert cfg in choices


@pytest.mark.parametrize("active_sms", (None, 40))
@pytest.mark.parametrize(("width", "rows"), [(128, 16), (512, 9), (640, 14)])
@torch.inference_mode()
def test_dsv4_short_gather_default_cuda_parity(
    active_sms: int | None, width: int, rows: int
) -> None:
    """Unmocked default DSV4 short-gather decode matches FP32 reference on CUDA."""
    device = require_b12x()
    page_size = 64
    num_pages = max(2, (width + page_size - 1) // page_size + 2)
    kv_rows = num_pages * page_size
    gen = torch.Generator(device="cpu").manual_seed(1200 + width + rows)
    k_nope = (
        (torch.randn(kv_rows, 448, generator=gen) * 0.2).to(torch.bfloat16).to(device)
    )
    k_rope = (
        (torch.randn(kv_rows, 64, generator=gen) * 0.1).to(torch.bfloat16).to(device)
    )
    swa_packed = pack_compressed_sparse_mla_kv_cache_reference(
        k_nope, k_rope, page_size=page_size
    )
    swa_cache = torch.empty(
        (num_pages + 1, swa_packed.shape[1]), device=device, dtype=swa_packed.dtype
    )
    swa_cache[0].fill_(0)
    swa_cache[1 : 1 + num_pages].copy_(swa_packed[:num_pages])
    q = (
        (torch.randn((rows, 32, 512), generator=gen) * 0.15)
        .to(torch.bfloat16)
        .to(device)
    )
    selected = (
        (torch.arange(width, dtype=torch.int32, device=device) + page_size)
        .unsqueeze(0)
        .expand(rows, width)
        .contiguous()
    )
    active = torch.full((rows,), width, dtype=torch.int32, device=device)
    out = torch.full((rows, 32, 512), float("nan"), dtype=torch.bfloat16, device=device)

    with limit_active_sm_count(active_sms, device=device):
        dev_id = detect_device(device).identity
        caps = compressed_sparse_mla.Caps(
            device=device,
            num_q_heads=32,
            max_q_rows=rows,
            max_width=width,
            swa_width=width,
            indexed_width=0,
            max_page_table_width=1,
            swa_page_size=page_size,
            indexed_page_size=page_size,
            cache_format="deepseek_v4",
            mode="decode",
            use_cuda_graph=False,
        )
        inv = compressed_sparse_mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa_cache,
            indexed_k_cache=None,
            attn_sink=None,
            out=out,
            return_lse=False,
            lse_scale="natural",
        )
        base_plan = compressed_sparse_mla.plan(caps, invocation=inv)
        unified_cfg = max(
            (
                cfg
                for _, cfg in COMPRESSED_MLA_TUNING.choices(base_plan.query, dev_id)
                if not cfg.single_pass
            ),
            key=lambda cfg: cfg.max_chunks_per_row,
        )
        plan = compressed_sparse_mla.plan(caps, invocation=inv, override=unified_cfg)
        bind_args = dict(
            q=q,
            swa_indices=selected,
            swa_lengths=active,
            indexed_indices=None,
            indexed_lengths=None,
            indexed_page_table=None,
        )
        run_args = dict(
            swa_k_cache=swa_cache,
            indexed_k_cache=None,
            attn_sink=None,
            sm_scale=_SM_SCALE,
            return_lse=False,
            lse_scale="natural",
        )

        def prepare_call(state):
            (spec,) = state.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            trial_out = torch.empty_like(out)
            binding = state.bind_for_preparation(scratch=scratch, **bind_args)
            return PreparedCall(
                run=lambda: state.run(binding, **run_args, out=trial_out),
                output=trial_out,
                owners=(),
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (plan.request(name="dsv4-short-gather", prepare_call=prepare_call),)
            )
            launch = plan.prepared.state.launch
            if dev_id.sm_count <= 64:
                expected_splits = dsv4_spark_short_gather_num_splits(
                    rows=rows,
                    heads=32,
                    num_chunks=(width + 63) // 64,
                    sm_count=dev_id.sm_count,
                    native_dsv4_h16=True,
                )
                assert expected_splits is not None
                assert launch.native_dsv4_h16 is True
                assert launch.num_splits == expected_splits
                assert rows * 2 * launch.num_splits <= dev_id.sm_count
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = compressed_sparse_mla.bind(plan, scratch=scratch, **bind_args)
            compressed_sparse_mla.run(plan=plan, binding=binding, **run_args, out=out)
            torch.cuda.synchronize(device)

    ref = compressed_sparse_mla_reference(
        q,
        swa_cache,
        selected,
        active,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        cache_format="deepseek_v4",
    )
    assert torch.isfinite(out.float()).all()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"cosine={cos}"
