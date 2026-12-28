# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, tuning, and SM120/SM121 CUDA parity tests for b12x.attention.isocast."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from b12x.attention.isocast._preparation import PagedIsoCastPool, scratch_specs
from b12x.attention.isocast._tuning import (
    HEAD_DIMS,
    ISOCAST_TUNING,
    MODES,
    PAGE_CELLS,
    PAGE_TOKENS,
    IsoCastConfig,
    IsoCastQuery,
    bytes_per_page,
    default_config,
    plane_specs,
    max_split_caps,
    resolve_pass2_grid,
    resolve_splits,
    validate_config,
    validate_query,
)
from b12x.attention.isocast.reference import (
    bisect_axis_raw_cpu,
    exact_gqa_decode_reference,
    fwht_block64,
    make_rademacher_signs,
)
from b12x.preparation import DeviceIdentity


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _fake_device(sm_count: int, cc: tuple[int, int] = (12, 1)) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=cc,
        sm_count=sm_count,
        product_name=f"Synthetic SM{cc[0]}{cc[1]} ({sm_count} SMs)",
    )


def test_isocast_lazy_import_without_cutlass():
    script = """
import sys
import builtins

orig_import = builtins.__import__
def guard(name, *args, **kwargs):
    if name == "cutlass" or name.startswith("cutlass."):
        raise ImportError("cutlass blocked in CPU-only import test")
    return orig_import(name, *args, **kwargs)

builtins.__import__ = guard
import b12x.attention.isocast as ic
import b12x.attention.isocast._tuning as ict
import b12x.attention.isocast.reference as icr
assert ic.META.qualname == "attention.isocast"
assert ict.ISOCAST_TUNING.component_id == "attention.isocast"
assert callable(icr.exact_gqa_decode_reference)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (proc.stderr, proc.stdout)


@pytest.mark.parametrize("sm_count", [40, 44, 48, 170, 188])
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("group_size", [1, 4, 8])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("max_exact_tokens", [0, 192])
@pytest.mark.parametrize("include_pack", [False, True])
def test_isocast_tuning_contract_invariants(
    sm_count: int,
    head_dim: int,
    group_size: int,
    mode: str,
    max_exact_tokens: int,
    include_pack: bool,
):
    dev = _fake_device(sm_count, cc=(12, 1) if sm_count <= 48 else (12, 0))
    for effort in ("off", "default", "audit"):
        query = IsoCastQuery(
            num_q_heads=4 * group_size,
            num_kv_heads=4,
            head_dim=head_dim,
            max_batch=2,
            max_pages_per_req=64,
            max_exact_tokens=max_exact_tokens,
            mode=mode,
            include_pack=include_pack,
            autotune_effort=effort,
        )
        validate_query(query)
        dcfg = default_config(query, dev)
        validate_config(query, dcfg, dev)
        choices = tuple(cfg for _, cfg in ISOCAST_TUNING.choices(query, dev))
        assert dcfg in choices, (
            f"default {dcfg} missing from choices for effort={effort}"
        )
        if effort == "off":
            assert choices == (dcfg,)
        for cfg in choices:
            validate_config(query, cfg, dev)
            encoded = ISOCAST_TUNING.encode_config(cfg)
            assert ISOCAST_TUNING.decode_config(encoded) == cfg
            m1, m_far, ex_start, k_loc = resolve_splits(
                bh=query.max_bh,
                cells=query.max_cells_per_req,
                t_ex=query.max_exact_tokens,
                head_dim=head_dim,
                num_sms=sm_count,
                config=cfg,
            )
            assert 1 <= m_far <= m1 <= 384
            assert 0 <= k_loc <= 64
            assert 0 <= ex_start <= m1
            m2, m2_far, ex_p2, p2_step = resolve_pass2_grid(
                bh=query.max_bh,
                cells=query.max_cells_per_req,
                head_dim=head_dim,
                num_sms=sm_count,
                k_loc=k_loc,
                page_tiled=cfg.page_tiled,
            )
            assert m2 >= 1 and m2_far >= 1 and ex_p2 >= 0
            assert p2_step == (4 if cfg.page_tiled else 1)


def test_isocast_audit_is_superset_of_default():
    dev = _fake_device(48)
    q_def = IsoCastQuery(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=256,
        max_exact_tokens=192,
        mode="balanced",
        autotune_effort="default",
    )
    q_aud = IsoCastQuery(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=256,
        max_exact_tokens=192,
        mode="balanced",
        autotune_effort="audit",
    )
    def_choices = {cfg for _, cfg in ISOCAST_TUNING.choices(q_def, dev)}
    aud_choices = {cfg for _, cfg in ISOCAST_TUNING.choices(q_aud, dev)}
    assert def_choices < aud_choices
    assert len(def_choices) == 12
    assert len(aud_choices) == 48


def test_isocast_plane_specs_alignment_and_compression():
    for head_dim, expected_ratio_min in ((64, 3.2), (128, 3.4), (256, 3.45)):
        specs = plane_specs(num_pages=4, num_kv_heads=4, head_dim=head_dim)
        assert len(specs) == 6
        p1_name, p1_shape, p1_dtype = specs[0]
        assert p1_name == "plane_p1" and p1_dtype == "uint8"
        assert p1_shape == (4, 4, PAGE_CELLS, 10 * head_dim + 128)
        assert p1_shape[-1] % 128 == 0
        bf16_page_bytes = 2 * 4 * PAGE_TOKENS * head_dim * 2
        packed_bytes = bytes_per_page(4, head_dim)
        assert bf16_page_bytes / packed_bytes >= expected_ratio_min

    pool = PagedIsoCastPool.allocate(2, 4, 128, device="cpu")
    assert pool.bytes_per_page() == bytes_per_page(4, 128)
    assert pool.nbytes() == 2 * bytes_per_page(4, 128)
    alias = PagedIsoCastPool(
        pool.plane_p1,
        pool.cell_stats,
        pool.plane_mo,
        pool.plane_v,
        pool.s_V,
        pool.plane_k_lsb,
    )
    assert alias.plane_p1.data_ptr() == pool.plane_p1.data_ptr()


def test_isocast_compile_jobs_distinguish_compile_knobs_and_bind_ordinal():
    from b12x.attention import isocast
    from b12x.preparation import CompileJob

    dev = _fake_device(48, cc=(12, 1))
    caps = isocast.Caps(
        device="cuda:0",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=16,
        max_exact_tokens=192,
        mode="balanced",
        include_pack=True,
    )
    p = isocast.plan(caps)
    c_base = IsoCastConfig(
        m_far_mult="default",
        decouple_exact=False,
        page_tiled=False,
        reduce_block_size=32,
        bisect_cap_1cta_sm=False,
    )
    c_launch_only = IsoCastConfig(
        m_far_mult="double",
        decouple_exact=True,
        page_tiled=False,
        reduce_block_size=32,
        bisect_cap_1cta_sm=False,
    )
    c_tiled = IsoCastConfig(page_tiled=True)
    c_red256 = IsoCastConfig(reduce_block_size=256)
    c_cap = IsoCastConfig(bisect_cap_1cta_sm=True)

    j_base = p._compile_jobs(c_base, dev)
    j_launch = p._compile_jobs(c_launch_only, dev)
    j_tiled = p._compile_jobs(c_tiled, dev)
    j_red256 = p._compile_jobs(c_red256, dev)
    j_cap = p._compile_jobs(c_cap, dev)

    assert len(j_base) == 2
    assert all(CompileJob.DEVICE_ORDINAL in job.args for job in j_base)
    assert j_base == j_launch
    assert j_base[0] != j_tiled[0] and j_base[1] == j_tiled[1]
    assert j_base[0] != j_red256[0] and j_base[1] == j_red256[1]
    assert j_base[0] == j_cap[0] and j_base[1] != j_cap[1]


def test_isocast_is_supported_and_supports_contracts(monkeypatch):
    import b12x._lib.gating as gating
    from b12x.attention import isocast

    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: True)
    caps_ok = isocast.Caps(
        device="cuda:0",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=16,
        max_exact_tokens=192,
    )
    for cc, expected in (
        ((12, 0), True),
        ((12, 1), True),
        ((10, 3), False),
        ((9, 0), False),
    ):
        monkeypatch.setattr(
            gating, "get_compute_capability", lambda _dev=None, _cc=cc: _cc
        )
        assert isocast.is_supported("cuda:0") is expected
        assert isocast.supports(caps_ok) is expected

    monkeypatch.setattr(gating, "get_compute_capability", lambda _dev=None: (12, 1))
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: False)
    assert not isocast.is_supported("cuda:0")
    assert not isocast.supports(caps_ok)

    # paged=False is rejected cleanly
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: True)
    caps_flat = isocast.Caps(
        device="cuda:0",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=16,
        max_exact_tokens=192,
        paged=False,
    )
    assert not isocast.supports(caps_flat)
    with pytest.raises(ValueError, match="paged=True"):
        isocast.plan(caps_flat)


def test_isocast_split_caps_envelope_covers_subbatch_shorter_context_and_max_splits():
    # Reproduces both Blocker #2 OOB scenarios (shorter context & sub-batch) + m_far==384 edge
    cases = [
        (1, 4, 128, 64, 192, 48),
        (8, 4, 128, 256, 192, 48),
        (1, 2, 128, 256, 192, 188),
        (4, 4, 256, 128, 0, 188),
    ]
    for max_b, h_kv, d, max_pages, max_ex, sms in cases:
        q = IsoCastQuery(
            num_q_heads=h_kv * 4,
            num_kv_heads=h_kv,
            head_dim=d,
            max_batch=max_b,
            max_pages_per_req=max_pages,
            max_exact_tokens=max_ex,
        )
        for decouple in (False, True):
            for mult in ("half", "default", "double"):
                cfg = IsoCastConfig(m_far_mult=mult, decouple_exact=decouple)
                m_cap, k_cap = max_split_caps(q, cfg, sms)
                specs = {
                    sp.name: sp
                    for sp in scratch_specs(q, cfg, torch.device("cpu"), num_sms=sms)
                }
                assert specs["isocast.m_chunk"].shape == (q.max_bh, q.group_size, m_cap)
                assert specs["isocast.m_ex"].shape == (q.max_bh, k_cap, q.group_size)
                for b in range(1, max_b + 1):
                    for cells in (1, 16, 64, q.max_cells_per_req):
                        if cells > q.max_cells_per_req:
                            continue
                        for t_ex in (0, min(32, max_ex), max_ex):
                            m1, m_far, ex_start, k_loc = resolve_splits(
                                bh=b * h_kv,
                                cells=cells,
                                t_ex=t_ex,
                                head_dim=d,
                                num_sms=sms,
                                config=cfg,
                            )
                            assert m1 <= m_cap, (b, cells, t_ex, m1, m_cap)
                            assert k_loc <= k_cap, (b, cells, t_ex, k_loc, k_cap)
                            assert ex_start >= 0 and ex_start + k_loc <= m1


def test_isocast_pool_requires_grad_and_alignment_rejected():
    pool = PagedIsoCastPool.allocate(1, 2, 64, device="cpu")
    # Unaligned sub-view for plane_p1 (offset by 1 byte)
    raw = torch.empty(pool.plane_p1.numel() + 1, dtype=torch.uint8)
    unaligned_p1 = raw[1:].view(pool.plane_p1.shape)
    if unaligned_p1.data_ptr() % 8 != 0:
        with pytest.raises(ValueError, match="8-byte aligned"):
            PagedIsoCastPool(
                unaligned_p1,
                pool.cell_stats,
                pool.plane_mo,
                pool.plane_v,
                pool.s_V,
                pool.plane_k_lsb,
            )
    grad_sv = pool.s_V.clone().requires_grad_(True)
    with pytest.raises(ValueError, match="must not require grad"):
        PagedIsoCastPool(
            pool.plane_p1,
            pool.cell_stats,
            pool.plane_mo,
            pool.plane_v,
            grad_sv,
            pool.plane_k_lsb,
        )


def test_isocast_validation_rejects_invalid_inputs():
    from b12x.attention import isocast

    with pytest.raises(ValueError, match="head_dim"):
        validate_query(
            IsoCastQuery(
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=96,
                max_batch=1,
                max_pages_per_req=4,
                max_exact_tokens=64,
            )
        )
    with pytest.raises(ValueError, match="group_size"):
        validate_query(
            IsoCastQuery(
                num_q_heads=32,
                num_kv_heads=2,
                head_dim=128,
                max_batch=1,
                max_pages_per_req=4,
                max_exact_tokens=64,
            )
        )
    q_ceil = IsoCastQuery(
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=4,
        max_exact_tokens=0,
        mode="ceiling",
        include_pack=False,
    )
    with pytest.raises(ValueError, match="ceiling"):
        validate_config(q_ceil, IsoCastConfig(page_tiled=True))
    with pytest.raises(ValueError, match="decouple_exact"):
        validate_config(q_ceil, IsoCastConfig(decouple_exact=True))
    with pytest.raises(ValueError, match="include_pack"):
        validate_config(q_ceil, IsoCastConfig(bisect_cap_1cta_sm=True))
    with pytest.raises(ValueError, match="CUDA device"):
        isocast.plan(
            isocast.Caps(
                device="cpu",
                num_q_heads=8,
                num_kv_heads=2,
                head_dim=128,
                max_batch=1,
                max_pages_per_req=4,
            )
        )


def test_isocast_reference_fwht_isometry_and_exact_gqa():
    torch.manual_seed(0)
    x = torch.randn(3, 4, 128, dtype=torch.float32)
    y = fwht_block64(x)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4, rtol=1e-4)
    assert torch.allclose(fwht_block64(y), x, atol=1e-4, rtol=1e-4)

    ax = bisect_axis_raw_cpu(128, lam_v=0.75, phase_cluster=False, use_stride=False)
    assert ax.shape == (256,) and ax.dtype == torch.float32 and torch.isfinite(ax).all()

    q = torch.randn(2, 8, 1, 128, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 64, 128, dtype=torch.bfloat16)
    v = torch.randn(2, 2, 64, 128, dtype=torch.bfloat16)
    out, lse = exact_gqa_decode_reference(q, k, v, return_lse=True)
    assert out.shape == (2, 1, 8, 128) and out.dtype == torch.bfloat16
    assert lse.shape == (2, 8) and lse.dtype == torch.float32
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("mode", ["ceiling", "balanced"])
@pytest.mark.parametrize("active_sms", [None, 40])
def test_isocast_pack_and_decode_parity_cuda(
    head_dim: int,
    mode: str,
    active_sms: int | None,
):
    from contextlib import nullcontext

    from b12x.attention import isocast
    from b12x.preparation import PreparationSession, limit_active_sm_count

    torch.manual_seed(42 + head_dim)
    dev = torch.device("cuda:0")
    batch, h_kv, g = 2, 4, 4
    h_q = h_kv * g
    num_pages_req = 4  # 2048 far tokens
    far_tokens = num_pages_req * PAGE_TOKENS
    t_ex = 64

    ctx = limit_active_sm_count(active_sms) if active_sms is not None else nullcontext()
    with ctx:
        caps = isocast.Caps(
            device=dev,
            num_q_heads=h_q,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            max_batch=batch,
            max_pages_per_req=num_pages_req,
            max_exact_tokens=t_ex,
            mode=mode,
            return_lse=True,
            include_pack=True,
        )
        p = isocast.plan(caps)
        with PreparationSession(device=dev, autotune=False) as session:
            p = session.prepare(
                (p.request(name="test", prepare_call=p._benchmark_call),)
            ).plans["test"]

        signs = make_rademacher_signs(head_dim, device=dev)
        k_far = (
            torch.randn(
                (batch, h_kv, far_tokens, head_dim), device=dev, dtype=torch.bfloat16
            )
            * 0.5
        )
        v_far = (
            torch.randn(
                (batch, h_kv, far_tokens, head_dim), device=dev, dtype=torch.bfloat16
            )
            * 0.5
        )
        k_ex_raw = (
            torch.randn((batch, h_kv, t_ex, head_dim), device=dev, dtype=torch.bfloat16)
            * 0.5
        )
        v_ex_raw = (
            torch.randn((batch, h_kv, t_ex, head_dim), device=dev, dtype=torch.bfloat16)
            * 0.5
        )
        q = (
            torch.randn((batch, h_q, 1, head_dim), device=dev, dtype=torch.bfloat16)
            * 0.45
        )

        # Inject a strong needle in far page 1 so softmax concentrates non-trivially.
        for b in range(batch):
            for h in range(h_kv):
                k_far[b, h, 700] = q[b, h * g, 0] * 2.5
                v_far[b, h, 700] = 2.0

        lam_d = torch.empty((batch, h_kv, head_dim), device=dev, dtype=torch.float32)
        signs_q = torch.empty((batch, h_kv, head_dim), device=dev, dtype=torch.float32)
        signs_k = torch.empty((batch, h_kv, head_dim), device=dev, dtype=torch.float32)
        isocast.compute_sb0_gauge(
            p,
            k_sb0=k_far[:, :, :PAGE_TOKENS, :].contiguous(),
            signs=signs,
            lam_d_out=lam_d,
            signs_q_out=signs_q,
            signs_k_out=signs_k,
        )

        k_ex_t = torch.empty_like(k_ex_raw)
        v_ex_t = torch.empty_like(v_ex_raw)
        isocast.transform_exact(
            p,
            k_in=k_ex_raw,
            v_in=v_ex_raw,
            signs=signs,
            signs_k=signs_k,
            k_out=k_ex_t,
            v_out=v_ex_t,
        )

        pool = isocast.PagedIsoCastPool.allocate(
            batch * num_pages_req, h_kv, head_dim, dev
        )
        page_table = torch.arange(
            batch * num_pages_req, device=dev, dtype=torch.int32
        ).reshape(batch, num_pages_req)
        vref_sum = torch.empty((batch, h_kv), device=dev, dtype=torch.float32)
        isocast.bisect_and_pack_paged(
            p,
            k_far_raw=k_far,
            v_far_raw=v_far,
            signs=signs,
            pool=pool,
            page_table=page_table,
            out_vref_sum=vref_sum,
            lam_d=lam_d,
            signs_k=signs_k,
        )

        # Pre-fill outputs with NaN to ensure non-vacuous write verification.
        out = torch.full(
            (batch, 1, h_q, head_dim), float("nan"), device=dev, dtype=torch.bfloat16
        )
        out_lse = torch.full(
            (batch, h_q), float("nan"), device=dev, dtype=torch.float32
        )
        num_cells = torch.full(
            (batch,), num_pages_req * PAGE_CELLS, device=dev, dtype=torch.int32
        )
        t_ex_dev = torch.full((batch,), t_ex, device=dev, dtype=torch.int32)
        binding = isocast.bind(
            p,
            q=q,
            k_exact=k_ex_t,
            v_exact=v_ex_t,
            pool=pool,
            page_table=page_table,
            num_cells_per_req=num_cells,
            t_ex_per_req=t_ex_dev,
            max_cells=num_pages_req * PAGE_CELLS,
            signs=signs,
            signs_q=signs_q,
            signs_k=signs_k,
            output=out,
            output_lse=out_lse,
        )
        got, got_lse = isocast.run(binding)
        torch.cuda.synchronize(dev)

        k_all = torch.cat((k_far, k_ex_raw), dim=2)
        v_all = torch.cat((v_far, v_ex_raw), dim=2)
        ref, ref_lse = exact_gqa_decode_reference(q, k_all, v_all, return_lse=True)

        assert torch.isfinite(got).all() and torch.isfinite(got_lse).all()
        cos = (
            torch.nn.functional.cosine_similarity(
                got.float().reshape(-1, head_dim),
                ref.float().reshape(-1, head_dim),
                dim=-1,
            )
            .min()
            .item()
        )
        assert cos >= 0.97, (
            f"min cosine {cos:.4f} < 0.97 for D={head_dim}, mode={mode}, sms={active_sms}"
        )
        lse_diff = (got_lse - ref_lse).abs().max().item()
        assert lse_diff < 0.35, f"max LSE diff {lse_diff:.4f} >= 0.35"


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isocast_cuda_graph_capture_and_live_tuning_cuda():
    from b12x.attention import isocast
    from b12x.preparation import PreparationSession

    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    batch, h_kv, g, head_dim = 1, 4, 8, 128
    h_q = h_kv * g
    num_pages_req = 4
    t_ex = 64

    caps = isocast.Caps(
        device=dev,
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        max_batch=batch,
        max_pages_per_req=num_pages_req,
        max_exact_tokens=t_ex,
        mode="balanced",
        include_pack=True,
    )
    p = isocast.plan(caps)
    with PreparationSession(device=dev, autotune=True) as session:
        p = session.prepare(
            (p.request(name="test", prepare_call=p._benchmark_call),)
        ).plans["test"]

    signs = make_rademacher_signs(head_dim, device=dev)
    k_far = (
        torch.randn(
            (batch, h_kv, num_pages_req * PAGE_TOKENS, head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    v_far = (
        torch.randn(
            (batch, h_kv, num_pages_req * PAGE_TOKENS, head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    k_ex_raw = (
        torch.randn((batch, h_kv, t_ex, head_dim), device=dev, dtype=torch.bfloat16)
        * 0.5
    )
    v_ex_raw = (
        torch.randn((batch, h_kv, t_ex, head_dim), device=dev, dtype=torch.bfloat16)
        * 0.5
    )
    q = torch.randn((batch, h_q, 1, head_dim), device=dev, dtype=torch.bfloat16) * 0.45

    k_ex_t = torch.empty_like(k_ex_raw)
    v_ex_t = torch.empty_like(v_ex_raw)
    isocast.transform_exact(
        p, k_in=k_ex_raw, v_in=v_ex_raw, signs=signs, k_out=k_ex_t, v_out=v_ex_t
    )
    pool = isocast.PagedIsoCastPool.allocate(num_pages_req, h_kv, head_dim, dev)
    page_table = torch.arange(num_pages_req, device=dev, dtype=torch.int32).reshape(
        1, num_pages_req
    )
    vref_sum = torch.empty((batch, h_kv), device=dev, dtype=torch.float32)
    isocast.bisect_and_pack_paged(
        p,
        k_far_raw=k_far,
        v_far_raw=v_far,
        signs=signs,
        pool=pool,
        page_table=page_table,
        out_vref_sum=vref_sum,
    )

    out_eager = torch.empty((batch, 1, h_q, head_dim), device=dev, dtype=torch.bfloat16)
    out_graph = torch.full(
        (batch, 1, h_q, head_dim), float("nan"), device=dev, dtype=torch.bfloat16
    )
    num_cells = torch.full(
        (batch,), num_pages_req * PAGE_CELLS, device=dev, dtype=torch.int32
    )
    t_ex_dev = torch.full((batch,), t_ex, device=dev, dtype=torch.int32)
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in p.prepared.state.scratch_specs()
    )

    b_eager = isocast.bind(
        p,
        scratch=scratch,
        q=q,
        k_exact=k_ex_t,
        v_exact=v_ex_t,
        pool=pool,
        page_table=page_table,
        num_cells_per_req=num_cells,
        t_ex_per_req=t_ex_dev,
        max_cells=num_pages_req * PAGE_CELLS,
        signs=signs,
        output=out_eager,
    )
    isocast.run(b_eager)
    torch.cuda.synchronize(dev)

    b_graph = isocast.bind(
        p,
        scratch=scratch,
        q=q,
        k_exact=k_ex_t,
        v_exact=v_ex_t,
        pool=pool,
        page_table=page_table,
        num_cells_per_req=num_cells,
        t_ex_per_req=t_ex_dev,
        max_cells=num_pages_req * PAGE_CELLS,
        signs=signs,
        output=out_graph,
    )
    g_obj = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_obj):
        isocast.run(b_graph)
    out_graph.fill_(float("nan"))
    g_obj.replay()
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out_graph).all()
    assert torch.allclose(out_graph.float(), out_eager.float(), atol=1e-2, rtol=1e-2)


def test_isocast_aliasing_autograd_and_non_cuda_rejected():
    from b12x.attention import isocast
    from b12x.attention.isocast._preparation import PreparedIsoCast, _check_no_alias

    # Non-CUDA device rejected before compile/cache lookup
    bad_caps = isocast.Caps(
        device="cpu",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        max_batch=1,
        max_pages_per_req=2,
        max_exact_tokens=32,
    )
    with pytest.raises(ValueError, match="CUDA device"):
        isocast.plan(bad_caps)

    # Alias detection rejects overlapping storage spans on CPU tensors
    base = torch.zeros((2, 16, 1, 128), dtype=torch.bfloat16)
    alias_view = base.view(2, 1, 16, 128)
    with pytest.raises(ValueError, match="must not alias q"):
        _check_no_alias("output", alias_view, (("q", base),))

    # Disjoint tensors pass alias check
    other = torch.zeros((2, 1, 16, 128), dtype=torch.bfloat16)
    _check_no_alias("output", other, (("q", base),))

    # requires_grad rejected
    from b12x.attention.isocast._preparation import _check_device_dtype

    grad_t = torch.zeros((4,), dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="must not require grad"):
        _check_device_dtype(
            "signs", grad_t, device=torch.device("cpu"), dtype=torch.float32
        )


def test_isocast_multigpu_launch_device_and_stream_isolation(monkeypatch):
    import collections
    import contextlib
    import sys
    from types import SimpleNamespace

    import b12x._lib.utils.device as device_utils
    from b12x.attention.isocast import _preparation as prep
    from b12x.attention.isocast._tuning import IsoCastConfig, IsoCastQuery

    active_dev = [torch.device("cuda:0")]
    observed = []

    @contextlib.contextmanager
    def fake_cuda_device(dev):
        prev = active_dev[0]
        active_dev[0] = torch.device(dev)
        try:
            yield
        finally:
            active_dev[0] = prev

    def fake_current_stream():
        return f"stream_for_{active_dev[0]}"

    class _FakeKernel:
        def __call__(self, *args):
            observed.append((str(active_dev[0]), args[-1]))

    fake_cutlass = SimpleNamespace(
        BFloat16="bf16",
        Float16="f16",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint8="u8",
    )
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    ptr_calls = [0]

    def fake_tensor_ptr(_t, _dt):
        ptr_calls[0] += 1
        return 0

    monkeypatch.setitem(
        sys.modules,
        "b12x.attention.isocast._kernels",
        SimpleNamespace(tensor_ptr=fake_tensor_ptr),
    )
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(device_utils, "current_cuda_stream", fake_current_stream)
    observed_sm_calls = []

    def fake_get_active_sm_count(dev, stream=None):
        observed_sm_calls.append((str(dev), str(active_dev[0]), stream))
        return 48

    monkeypatch.setattr(
        "b12x.preparation.get_active_sm_count", fake_get_active_sm_count
    )

    q = IsoCastQuery(
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=64,
        max_batch=1,
        max_pages_per_req=2,
        max_exact_tokens=32,
        include_pack=False,
    )
    cfg = IsoCastConfig(decouple_exact=False, page_tiled=False)
    fk = _FakeKernel()
    state = prep.PreparedIsoCast(
        query=q,
        config=cfg,
        device=torch.device("cuda:1"),
        num_sms=48,
        decode_programs=collections.defaultdict(lambda: fk),
        pack_programs=None,
        dummy_buf=torch.zeros((16,), dtype=torch.int64),
        zero_bh=None,
        bisect_ax_plain=None,
        bisect_ax_phase=None,
    )
    dummy_q = torch.zeros((1, 16, 1, 64), dtype=torch.bfloat16)
    dummy_ex = torch.zeros((1, 4, 32, 64), dtype=torch.bfloat16)
    dummy_i32 = torch.zeros((1, 2), dtype=torch.int32)
    dummy_1d = torch.zeros((1,), dtype=torch.int32)
    pool = SimpleNamespace(
        plane_p1=dummy_1d,
        cell_stats=dummy_1d,
        plane_mo=dummy_1d,
        plane_v=dummy_1d,
        s_V=dummy_1d,
        plane_k_lsb=dummy_1d,
        max_pages=2,
        num_kv_heads=4,
        head_dim=64,
        device=torch.device("cuda:1"),
    )
    ws = {
        spec.name: torch.zeros(spec.shape, dtype=spec.dtype)
        for spec in state.scratch_specs()
    }
    binding = prep.Binding(
        plan=SimpleNamespace(),
        q=dummy_q,
        k_exact=dummy_ex,
        v_exact=dummy_ex,
        pool=pool,
        page_table=dummy_i32,
        num_cells_per_req=dummy_1d,
        t_ex_per_req=dummy_1d,
        max_cells=32,
        signs=torch.ones((64,), dtype=torch.float32),
        output=torch.zeros((1, 1, 16, 64), dtype=torch.bfloat16),
        output_lse=None,
        ws=ws,
        softmax_scale=0.125,
    )
    # Pre-bind builds pointer tuples and queries active SM count once; repeated run() does zero extra queries or ptr wraps.
    p1_a, red_a, p2_a, m_a = state._build_launch_args(binding)
    cached_binding = prep.Binding(
        plan=binding.plan,
        q=binding.q,
        k_exact=binding.k_exact,
        v_exact=binding.v_exact,
        pool=binding.pool,
        page_table=binding.page_table,
        num_cells_per_req=binding.num_cells_per_req,
        t_ex_per_req=binding.t_ex_per_req,
        max_cells=binding.max_cells,
        signs=binding.signs,
        output=binding.output,
        output_lse=binding.output_lse,
        ws=binding.ws,
        softmax_scale=binding.softmax_scale,
        pass1_args=p1_a,
        reduce_p1_args=red_a,
        pass2_args=p2_a,
        merge_args=m_a,
    )
    assert observed_sm_calls == [("cuda:1", "cuda:1", "stream_for_cuda:1")]
    ptrs_after_bind = ptr_calls[0]
    assert ptrs_after_bind > 0
    state.run(cached_binding)
    state.run(cached_binding)
    assert active_dev[0] == torch.device("cuda:0")
    assert len(observed) == 8
    assert all(dev == "cuda:1" and st == "stream_for_cuda:1" for dev, st in observed), (
        f"bad device/stream isolation: {observed}"
    )
    assert observed_sm_calls == [("cuda:1", "cuda:1", "stream_for_cuda:1")]
    assert ptr_calls[0] == ptrs_after_bind


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isocast_benchmark_call_refcount_and_no_owner_leak_cuda():
    from b12x.attention import isocast
    from b12x.preparation import PreparationSession

    dev = torch.device("cuda:0")
    caps = isocast.Caps(
        device=dev,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=64,
        max_batch=1,
        max_pages_per_req=2,
        max_exact_tokens=32,
        mode="balanced",
        include_pack=False,
    )
    p = isocast.plan(caps)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        res = session.prepare(
            (p.request(name="leak_check", prepare_call=p._benchmark_call),)
        )
        prepared_plan = res.plans["leak_check"]
        assert prepared_plan.prepared.owners == ()
        # Multiple benchmark_call opens share one fixture and close idempotently
        c1 = p._benchmark_call(prepared_plan.prepared.state)
        c2 = p._benchmark_call(prepared_plan.prepared.state)
        assert c1.owners == () and c2.owners == ()
        assert c1.output is c2.output
        c1.close()
        c1.close()  # idempotent
        c2.close()


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isocast_shorter_context_subbatch_clamped_lengths_and_append_cuda():
    from b12x.attention import isocast
    from b12x.preparation import PreparationSession

    torch.manual_seed(314)
    dev = torch.device("cuda:0")
    h_q, h_kv, d = 16, 4, 128
    max_b, max_pages, max_ex = 4, 4, 192
    caps = isocast.Caps(
        device=dev,
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=d,
        max_batch=max_b,
        max_pages_per_req=max_pages,
        max_exact_tokens=max_ex,
        mode="balanced",
        include_pack=True,
    )
    cfg = IsoCastConfig(decouple_exact=True, page_tiled=True)
    p = isocast.plan(caps, override=cfg)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        p = session.prepare(
            (p.request(name="edge", prepare_call=p._benchmark_call),)
        ).plans["edge"]

        state = p.prepared.state
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch_specs()
        )
        signs = make_rademacher_signs(d, device=dev)

        # Host validation checks on pack/transform helpers
        with pytest.raises(ValueError, match="q_sb0 shape mismatch"):
            isocast.compute_sb0_gauge(
                p,
                k_sb0=torch.zeros((1, h_kv, 16, d), device=dev, dtype=torch.bfloat16),
                signs=signs,
                lam_d_out=torch.empty((1, h_kv, d), device=dev, dtype=torch.float32),
                signs_q_out=torch.empty((1, h_kv, d), device=dev, dtype=torch.float32),
                signs_k_out=torch.empty((1, h_kv, d), device=dev, dtype=torch.float32),
                q_sb0=torch.zeros((1, 0, 16, d), device=dev, dtype=torch.bfloat16),
            )
        with pytest.raises(ValueError, match="signs_k must have shape"):
            isocast.transform_exact(
                p,
                k_in=torch.zeros((1, h_kv, 8, d), device=dev, dtype=torch.bfloat16),
                v_in=torch.zeros((1, h_kv, 8, d), device=dev, dtype=torch.bfloat16),
                signs=signs,
                signs_k=torch.ones((d,), device=dev, dtype=torch.float32),
                k_out=torch.empty((1, h_kv, 16, d), device=dev, dtype=torch.bfloat16),
                v_out=torch.empty((1, h_kv, 16, d), device=dev, dtype=torch.bfloat16),
            )

        # Pack 1 page (512 far tokens) + 63 exact tokens + 1 k_new/v_new appended at slot 2
        n_pages_used = 1
        far_toks = n_pages_used * PAGE_TOKENS
        t_ex_pre = 63
        k_far = (
            torch.randn((1, h_kv, far_toks, d), device=dev, dtype=torch.bfloat16) * 0.5
        )
        v_far = (
            torch.randn((1, h_kv, far_toks, d), device=dev, dtype=torch.bfloat16) * 0.5
        )
        k_ex_raw = (
            torch.randn((1, h_kv, t_ex_pre, d), device=dev, dtype=torch.bfloat16) * 0.5
        )
        v_ex_raw = (
            torch.randn((1, h_kv, t_ex_pre, d), device=dev, dtype=torch.bfloat16) * 0.5
        )
        k_new = torch.randn((1, h_kv, 1, d), device=dev, dtype=torch.bfloat16) * 0.5
        v_new = torch.randn((1, h_kv, 1, d), device=dev, dtype=torch.bfloat16) * 0.5
        q_tok = torch.randn((1, h_q, 1, d), device=dev, dtype=torch.bfloat16) * 0.5

        pool = isocast.PagedIsoCastPool.allocate(4, h_kv, d, device=dev)
        page_table = torch.tensor([[0]], device=dev, dtype=torch.int32)
        vref_sum = torch.empty((1, h_kv), device=dev, dtype=torch.float32)
        # Test pack with empty scratch=() (allocates only the 3 pack buffers)
        isocast.bisect_and_pack_paged(
            p,
            k_far_raw=k_far,
            v_far_raw=v_far,
            signs=signs,
            pool=pool,
            page_table=page_table,
            out_vref_sum=vref_sum,
        )
        # Place exact KV into slot 2 of a 3-slot pool and reference via k_ex_slot_ids=[2]
        k_ex_pool = torch.zeros((3, h_kv, max_ex, d), device=dev, dtype=torch.bfloat16)
        v_ex_pool = torch.zeros((3, h_kv, max_ex, d), device=dev, dtype=torch.bfloat16)
        isocast.transform_exact(
            p,
            k_in=k_ex_raw,
            v_in=v_ex_raw,
            signs=signs,
            k_out=k_ex_pool[2:3],
            v_out=v_ex_pool[2:3],
        )
        out = torch.full((1, 1, h_q, d), float("nan"), device=dev, dtype=torch.bfloat16)
        b_obj = isocast.bind(
            p,
            scratch=scratch,
            q=q_tok,
            k_exact=k_ex_pool,
            v_exact=v_ex_pool,
            pool=pool,
            page_table=page_table,
            num_cells_per_req=torch.tensor([PAGE_CELLS], device=dev, dtype=torch.int32),
            t_ex_per_req=torch.tensor([t_ex_pre + 1], device=dev, dtype=torch.int32),
            max_cells=PAGE_CELLS,
            signs=signs,
            output=out,
            k_new=k_new,
            v_new=v_new,
            k_ex_slot_ids=torch.tensor([2], device=dev, dtype=torch.int32),
        )
        isocast.run(b_obj)
        torch.cuda.synchronize(dev)

        k_all = torch.cat([k_far, k_ex_raw, k_new], dim=2)
        v_all = torch.cat([v_far, v_ex_raw, v_new], dim=2)
        ref = exact_gqa_decode_reference(q_tok, k_all, v_all)
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos >= 0.97, f"sub-batch/shorter-context/append cosine={cos:.4f} < 0.97"

        # Out-of-range device num_cells_per_req and t_ex_per_req must clamp safely without GPU fault
        out_clamped = torch.full(
            (1, 1, h_q, d), float("nan"), device=dev, dtype=torch.bfloat16
        )
        b_clamp = isocast.bind(
            p,
            scratch=scratch,
            q=q_tok,
            k_exact=k_ex_pool,
            v_exact=v_ex_pool,
            pool=pool,
            page_table=page_table,
            num_cells_per_req=torch.tensor([999999], device=dev, dtype=torch.int32),
            t_ex_per_req=torch.tensor([999999], device=dev, dtype=torch.int32),
            max_cells=PAGE_CELLS,
            signs=signs,
            output=out_clamped,
            k_ex_slot_ids=torch.tensor([2], device=dev, dtype=torch.int32),
        )
        isocast.run(b_clamp)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out_clamped).all()


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isocast_max_exact_tokens_zero_autotune_and_run_cuda():
    from b12x.attention import isocast
    from b12x.preparation import PreparationSession

    torch.manual_seed(271)
    dev = torch.device("cuda:0")
    h_q, h_kv, d = 16, 4, 128
    caps = isocast.Caps(
        device=dev,
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=d,
        max_batch=1,
        max_pages_per_req=2,
        max_exact_tokens=0,
        mode="balanced",
        include_pack=True,
    )
    p = isocast.plan(caps)
    with PreparationSession(device=dev, autotune=True, compile_workers=1) as session:
        res = session.prepare(
            (p.request(name="zero_ex", prepare_call=p._benchmark_call),)
        )
        p = res.plans["zero_ex"]
        assert p.prepared.owners == ()

        pool = isocast.PagedIsoCastPool.allocate(2, h_kv, d, device=dev)
        signs = make_rademacher_signs(d, device=dev)
        k_far = (
            torch.randn((1, h_kv, 2 * PAGE_TOKENS, d), device=dev, dtype=torch.bfloat16)
            * 0.5
        )
        v_far = (
            torch.randn((1, h_kv, 2 * PAGE_TOKENS, d), device=dev, dtype=torch.bfloat16)
            * 0.5
        )
        pt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
        isocast.bisect_and_pack_paged(
            p,
            k_far_raw=k_far,
            v_far_raw=v_far,
            signs=signs,
            pool=pool,
            page_table=pt,
            out_vref_sum=torch.empty((1, h_kv), device=dev, dtype=torch.float32),
        )
        q_tok = torch.randn((1, h_q, 1, d), device=dev, dtype=torch.bfloat16) * 0.5
        k_ex0 = torch.empty((1, h_kv, 0, d), device=dev, dtype=torch.bfloat16)
        v_ex0 = torch.empty((1, h_kv, 0, d), device=dev, dtype=torch.bfloat16)
        out = torch.full((1, 1, h_q, d), float("nan"), device=dev, dtype=torch.bfloat16)
        b_obj = isocast.bind(
            p,
            q=q_tok,
            k_exact=k_ex0,
            v_exact=v_ex0,
            pool=pool,
            page_table=pt,
            num_cells_per_req=torch.tensor(
                [2 * PAGE_CELLS], device=dev, dtype=torch.int32
            ),
            t_ex_per_req=torch.tensor([0], device=dev, dtype=torch.int32),
            max_cells=2 * PAGE_CELLS,
            signs=signs,
            output=out,
        )
        isocast.run(b_obj)
        torch.cuda.synchronize(dev)
        ref = exact_gqa_decode_reference(q_tok, k_far, v_far)
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos >= 0.97, f"max_exact_tokens=0 cosine={cos:.4f} < 0.97"


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isocast_phase_cluster_wd_1d_and_modes_stride_m_cuda():
    """Verify Blocker 1 (phase_cluster=True with 1D (D,) w_d across B*H_kv > 1), b<=0 guards,
    accurate/fast modes, and stride_m=2 output layout on SM121 CUDA."""
    from b12x.attention import isocast
    from b12x.preparation import PreparationSession

    torch.manual_seed(789)
    dev = torch.device("cuda:0")
    b, h_kv, g, d = 2, 4, 4, 128
    h_q = h_kv * g
    num_pages_req = 2
    far_tokens = num_pages_req * PAGE_TOKENS
    t_ex = 64

    for mode, stride_m in (("accurate", 2), ("fast", 1)):
        caps = isocast.Caps(
            device=dev,
            num_q_heads=h_q,
            num_kv_heads=h_kv,
            head_dim=d,
            max_batch=b,
            max_pages_per_req=num_pages_req,
            max_exact_tokens=t_ex,
            mode=mode,
            stride_m=stride_m,
            include_pack=True,
        )
        p = isocast.plan(caps)
        with PreparationSession(
            device=dev, autotune=False, compile_workers=1
        ) as session:
            p = session.prepare(
                (p.request(name=f"iso_{mode}", prepare_call=p._benchmark_call),)
            ).plans[f"iso_{mode}"]

            pool = isocast.PagedIsoCastPool.allocate(b * num_pages_req, h_kv, d, dev)
            signs = make_rademacher_signs(d, device=dev)
            k_far = torch.randn(
                (b, h_kv, far_tokens, d), device=dev, dtype=torch.bfloat16
            )
            v_far = torch.randn(
                (b, h_kv, far_tokens, d), device=dev, dtype=torch.bfloat16
            )
            k_ex_raw = torch.randn((b, h_kv, t_ex, d), device=dev, dtype=torch.bfloat16)
            v_ex_raw = torch.randn((b, h_kv, t_ex, d), device=dev, dtype=torch.bfloat16)
            k_ex = torch.empty_like(k_ex_raw)
            v_ex = torch.empty_like(v_ex_raw)
            pt = torch.arange(b * num_pages_req, device=dev, dtype=torch.int32).view(
                b, num_pages_req
            )
            out_vref = torch.zeros((b, h_kv), device=dev, dtype=torch.float32)

            if mode == "accurate":
                # Wrong 3D w_d must be rejected; kernel indexes 1D shared (D,) coordinate weights
                with pytest.raises(ValueError, match="w_d must have shape"):
                    isocast.bisect_and_pack_paged(
                        p,
                        k_far_raw=k_far,
                        v_far_raw=v_far,
                        pool=pool,
                        page_table=pt,
                        signs=signs,
                        out_vref_sum=out_vref,
                        phase_cluster=True,
                        w_d=torch.ones((b, h_kv, d), device=dev, dtype=torch.float32),
                    )
                # Empty batch b=0 must be rejected in transform_exact and bisect_and_pack_paged
                with pytest.raises(ValueError):
                    isocast.transform_exact(
                        p,
                        k_in=k_ex_raw[:0],
                        v_in=v_ex_raw[:0],
                        k_out=k_ex[:0],
                        v_out=v_ex[:0],
                        signs=signs,
                    )
                with pytest.raises(ValueError):
                    isocast.bisect_and_pack_paged(
                        p,
                        k_far_raw=k_far[:0],
                        v_far_raw=v_far[:0],
                        pool=pool,
                        page_table=pt[:0],
                        signs=signs,
                        out_vref_sum=out_vref[:0],
                    )

            # 1D (D,) w_d with phase_cluster=True and b*h_kv = 8 > 1
            w_d_1d = torch.linspace(0.5, 1.5, d, device=dev, dtype=torch.float32)
            isocast.bisect_and_pack_paged(
                p,
                k_far_raw=k_far,
                v_far_raw=v_far,
                pool=pool,
                page_table=pt,
                signs=signs,
                out_vref_sum=out_vref,
                phase_cluster=(mode == "accurate"),
                w_d=w_d_1d if mode == "accurate" else None,
            )
            isocast.transform_exact(
                p, k_in=k_ex_raw, v_in=v_ex_raw, k_out=k_ex, v_out=v_ex, signs=signs
            )
            q = torch.randn((b, h_q, 1, d), device=dev, dtype=torch.bfloat16)
            out = torch.full(
                (b, 1, h_q, d), float("nan"), device=dev, dtype=torch.bfloat16
            )
            binding = isocast.bind(
                p,
                q=q,
                k_exact=k_ex,
                v_exact=v_ex,
                pool=pool,
                page_table=pt,
                num_cells_per_req=torch.full(
                    (b,), far_tokens // 32, device=dev, dtype=torch.int32
                ),
                t_ex_per_req=torch.full((b,), t_ex, device=dev, dtype=torch.int32),
                max_cells=far_tokens // 32,
                signs=signs,
                output=out,
            )
            isocast.run(binding)
            torch.cuda.synchronize(dev)

            ref = exact_gqa_decode_reference(
                q,
                torch.cat((k_far, k_ex_raw), dim=2),
                torch.cat((v_far, v_ex_raw), dim=2),
            )
            got = out[:, 0, :, :].float()
            ref_f = ref[:, 0, :, :].float()
            assert torch.isfinite(got).all()
            cos = torch.nn.functional.cosine_similarity(
                got.reshape(-1), ref_f.reshape(-1), dim=0
            ).item()
            assert cos >= 0.97, f"mode={mode} stride_m={stride_m} cos={cos:.4f}"
