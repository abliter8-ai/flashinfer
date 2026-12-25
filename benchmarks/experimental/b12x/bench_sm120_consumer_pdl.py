"""Chained SM120 producer->consumer CUDA-graph A/B benchmark for consumer PDL.

Measures wall-clock CUDA-graph replay latency (us/chain) and post-replay 0-ULP
bit-exact output parity with consumer PDL disabled (``use_pdl=False`` /
``B12X_SM120_CONSUMER_PDL=0``) vs enabled (``use_pdl=True`` /
``B12X_SM120_CONSUMER_PDL=1``) across realistic data-dependent decode chains:

  1. ``mxfp8_chain``: ``bf16_tc_gemv -> mxfp8_tc_gemv -> mxfp8_tc_gemv``
  2. ``mla_wo_chain``: ``mla_decode -> mla_merge -> grouped_woa_tc_gemv``
  3. ``bf16_dual_chain``: ``dual_tc_gemv -> bf16_tc_gemv`` (M <= 32)
  4. ``paged_kv_chain``: ``paged_kv_write (bfloat16) -> bf16_tc_gemv(k_cache)``
  5. ``mxfp8_rhs_prefetch_ab`` (opt-in): ``ClusterMhcPostYNorm(use_pdl=True) -> mxfp8_tc_gemv(use_pdl=True, rhs_prefetch_ready=False vs True)`` across N in (1536, 2112, 5120), K=5120

Run ``--dry-run`` on CPU to validate benchmark matrix construction without GPUs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import statistics
import sys

import torch


@dataclass(frozen=True)
class BenchSpec:
    chain: str
    m_rows: int
    description: str
    out_features: int = 0


@dataclass(frozen=True)
class BenchResult:
    chain: str
    m_rows: int
    description: str
    pdl_off_us: float
    pdl_on_us: float
    bit_exact: bool

    @property
    def speedup(self) -> float:
        return self.pdl_off_us / self.pdl_on_us if self.pdl_on_us > 0.0 else 0.0


def build_benchmark_matrix(
    chains: tuple[str, ...],
    m_values: tuple[int, ...],
) -> list[BenchSpec]:
    specs: list[BenchSpec] = []
    for chain in chains:
        for m in m_values:
            if m < 1:
                raise ValueError(f"M must be >= 1, got {m}")
            if chain == "mxfp8_chain":
                if m > 64:
                    continue
                specs.append(
                    BenchSpec(
                        chain=chain,
                        m_rows=m,
                        description=f"M={m} bf16_tc(2048x2048)->mxfp8(2048x2048)->mxfp8(2048x2048)",
                    )
                )
            elif chain == "mla_wo_chain":
                if m > 16:
                    continue
                specs.append(
                    BenchSpec(
                        chain=chain,
                        m_rows=m,
                        description=f"M={m} mla_decode(8h)->mla_merge->grouped_woa(2x1024x2048)",
                    )
                )
            elif chain == "bf16_dual_chain":
                if m > 32:
                    continue
                specs.append(
                    BenchSpec(
                        chain=chain,
                        m_rows=m,
                        description=f"M={m} dual_tc(2048+256x2048)->bf16_tc(512x2048)",
                    )
                )
            elif chain == "paged_kv_chain":
                if m > 64:
                    continue
                specs.append(
                    BenchSpec(
                        chain=chain,
                        m_rows=m,
                        description=f"M={m} paged_kv_write(bf16)->bf16_tc(k_cache, 512x1024)",
                    )
                )
            elif chain == "mxfp8_rhs_prefetch_ab":
                if m > 64:
                    continue
                for n_out in (1536, 2112, 5120):
                    specs.append(
                        BenchSpec(
                            chain=chain,
                            m_rows=m,
                            out_features=n_out,
                            description=(
                                f"M={m} mhc_post_y_norm(pdl=1)->"
                                f"mxfp8_tc({n_out}x5120, sk=1, w=4, rhs_prefetch=0 vs 1)"
                            ),
                        )
                    )
            else:
                raise ValueError(f"Unknown chain {chain!r}")
    return specs


def _make_mxfp8_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mag = torch.randint(0, 120, (n, k), generator=gen, dtype=torch.uint8)
    sign = torch.randint(0, 2, (n, k), generator=gen, dtype=torch.uint8) << 7
    vals = (mag | sign).to(device)
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 32) + 3) // 4
    scales = torch.randint(
        122, 127, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    return vals, scales


def _capture_and_time_graph(
    fn,
    *,
    poison_fn,
    snapshot_fn,
    device: torch.device,
    repeats: int,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> tuple[float, tuple[torch.Tensor, ...]]:
    """Verify a single-chain poisoned CUDA-graph replay, then capture and time
    ``fn`` repeated ``repeats`` times."""
    l2_buf = (
        torch.empty(160 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
        if flush_l2
        else None
    )
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)

    # Validate a separate single-chain graph after poisoning so later repetitions
    # in the timing graph can never mask a broken producer->consumer dependency.
    validate_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(validate_graph):
        fn()
    torch.cuda.synchronize(device)

    poison_fn()
    torch.cuda.synchronize(device)
    validate_graph.replay()
    torch.cuda.synchronize(device)
    replayed_snapshot = tuple(t.clone() for t in snapshot_fn())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            fn()
    torch.cuda.synchronize(device)

    # Also validate a poisoned multi-repeat replay so inter-iteration overlap
    # and reused split-K scratch/flags stay bit-exact with the single-chain snapshot.
    poison_fn()
    torch.cuda.synchronize(device)
    graph.replay()
    torch.cuda.synchronize(device)
    repeated_snapshot = tuple(t.clone() for t in snapshot_fn())
    if not _snapshots_bit_exact(repeated_snapshot, replayed_snapshot):
        raise RuntimeError(
            "multi-repeat CUDA-graph replay diverged from single-chain snapshot"
        )

    for _ in range(warmup):
        if l2_buf is not None:
            l2_buf.zero_()
        graph.replay()
    torch.cuda.synchronize(device)

    times_us: list[float] = []
    for _ in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        graph.replay()
        ev_end.record()
        ev_end.synchronize()
        times_us.append((ev_start.elapsed_time(ev_end) * 1000.0) / repeats)
    return float(statistics.median(times_us)), replayed_snapshot


def _snapshots_bit_exact(
    a: tuple[torch.Tensor, ...], b: tuple[torch.Tensor, ...]
) -> bool:
    if len(a) != len(b):
        return False
    for ta, tb in zip(a, b, strict=True):
        if ta.dtype == torch.bfloat16:
            if not torch.equal(ta.view(torch.uint16), tb.view(torch.uint16)):
                return False
        elif ta.dtype == torch.float32:
            if not torch.equal(ta.view(torch.uint32), tb.view(torch.uint32)):
                return False
        else:
            if not torch.equal(ta, tb):
                return False
    return True


def _run_mxfp8_chain(
    spec: BenchSpec,
    *,
    device: torch.device,
    ordinal: int,
    repeats: int,
    warmup: int,
    iters: int,
    flush_l2: bool,
    rhs_prefetch_ready: bool = False,
) -> BenchResult:
    from b12x.gemm.bf16_gemv._tensor_core import (
        compile_tc_projection,
        tc_splitk_flags_bytes,
        tc_splitk_scratch_bytes,
    )
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        compile_mxfp8_tc_gemv,
        mxfp8_tc_gemv_flags_bytes,
        mxfp8_tc_gemv_workspace_bytes,
    )

    m, n, k, sk = spec.m_rows, 2048, 2048, 2
    gen = torch.Generator(device="cpu").manual_seed(100 + m)
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w0 = (torch.randn((n, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w1, s1 = _make_mxfp8_weight(n, k, device, seed=201 + m)
    w2, s2 = _make_mxfp8_weight(n, k, device, seed=301 + m)

    sc0 = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl0 = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    sc1 = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl1 = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    sc2 = torch.empty_like(sc1)
    fl2 = torch.zeros_like(fl1)

    h0 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    h1 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    def _make_runner(use_pdl: bool):
        f0 = compile_tc_projection(ordinal, m, sk, n, k, "bfloat16", use_pdl=use_pdl)
        f1 = compile_mxfp8_tc_gemv(
            ordinal,
            n,
            k,
            k,
            m,
            sk,
            4,
            use_pdl=use_pdl,
            rhs_prefetch_ready=rhs_prefetch_ready,
        )
        f2 = compile_mxfp8_tc_gemv(
            ordinal,
            n,
            k,
            k,
            m,
            sk,
            4,
            use_pdl=use_pdl,
            rhs_prefetch_ready=rhs_prefetch_ready,
        )

        def _run():
            f0(x, w0, h0, scratch=sc0, flags=fl0)
            f1(h0, w1, s1, h1, sc1, fl1, None)
            f2(h1, w2, s2, out, sc2, fl2, None)

        return _run

    poison = lambda: (h0.zero_(), h1.zero_(), out.zero_())
    snap = lambda: (h0, h1, out)
    off_us, snap_off = _capture_and_time_graph(
        _make_runner(False),
        poison_fn=poison,
        snapshot_fn=snap,
        device=device,
        repeats=repeats,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
    )
    on_us, snap_on = _capture_and_time_graph(
        _make_runner(True),
        poison_fn=poison,
        snapshot_fn=snap,
        device=device,
        repeats=repeats,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
    )
    return BenchResult(
        chain=spec.chain,
        m_rows=spec.m_rows,
        description=spec.description,
        pdl_off_us=off_us,
        pdl_on_us=on_us,
        bit_exact=_snapshots_bit_exact(snap_off, snap_on),
    )


def _run_mla_wo_chain(
    spec: BenchSpec,
    *,
    device: torch.device,
    ordinal: int,
    repeats: int,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> BenchResult:
    from b12x.attention._shared.mla import kernel as mla_kernel
    from b12x.attention._shared.mla.compressed_reference import (
        COMPRESSED_SPARSE_MLA_HEAD_DIM,
        COMPRESSED_SPARSE_MLA_NOPE_DIM,
        COMPRESSED_SPARSE_MLA_ROPE_DIM,
        pack_compressed_sparse_mla_kv_cache_reference,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLAScratchCaps,
        _compressed_sparse_mla_scratch_layout,
        _materialize_compressed_sparse_mla_scratch,
    )
    from b12x.gemm.wo_projection._tc_gemv import (
        compile_grouped_woa_tc_gemv,
        wo_a16_tc_gemv_flags_bytes,
        wo_a16_tc_gemv_splitk_bytes,
    )

    rows, heads = spec.m_rows, 8
    main_w, extra_w = 128, 256
    gen = torch.Generator(device=device).manual_seed(400 + rows)
    q = torch.empty(
        (rows, heads, COMPRESSED_SPARSE_MLA_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    ).normal_(0.0, 0.25, generator=gen)

    def _pack(tokens: int) -> torch.Tensor:
        kn = torch.empty(
            (tokens, COMPRESSED_SPARSE_MLA_NOPE_DIM), dtype=torch.float32, device=device
        ).normal_(0.0, 0.3, generator=gen)
        kr = torch.empty(
            (tokens, COMPRESSED_SPARSE_MLA_ROPE_DIM), dtype=torch.float32, device=device
        ).normal_(0.0, 0.3, generator=gen)
        return pack_compressed_sparse_mla_kv_cache_reference(kn, kr, page_size=64)

    mc = _pack(main_w)
    mi = torch.arange(main_w, device=device, dtype=torch.int32).repeat(rows, 1)
    ec = _pack(extra_w)
    ei = torch.arange(extra_w, device=device, dtype=torch.int32).repeat(rows, 1)
    ml = torch.full((rows,), main_w, dtype=torch.int32, device=device)
    el = torch.full((rows,), extra_w, dtype=torch.int32, device=device)

    caps = B12XCompressedSparseMLAScratchCaps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=main_w + extra_w,
        head_dim=COMPRESSED_SPARSE_MLA_HEAD_DIM,
        v_head_dim=COMPRESSED_SPARSE_MLA_HEAD_DIM,
        max_chunks_per_row=8,
        page_size=64,
    )
    layout = _compressed_sparse_mla_scratch_layout(caps)
    storage = torch.zeros(layout.nbytes, dtype=torch.uint8, device=device)
    ws = _materialize_compressed_sparse_mla_scratch(caps, storage, layout, None)

    groups, rank, width, sk = 2, 1024, 2048, 2
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=501 + rows)
    pos = torch.arange(rows, dtype=torch.int64, device=device)
    cs_cache = torch.randn((32, 64), device=device, dtype=torch.float32)
    wo_sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(rows, groups, rank, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    wo_fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, sk) // 4,
        dtype=torch.uint32,
        device=device,
    )
    mla_mid = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, groups * rank), dtype=torch.bfloat16, device=device)

    mla_kwargs = dict(
        q_all=q,
        swa_k_cache=mc,
        swa_indices=mi,
        swa_topk_lengths=ml,
        indexed_k_cache=ec,
        indexed_indices=ei,
        indexed_topk_lengths=el,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        forced_num_splits=4,
    )
    wo_off = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, rows, sk, 4, use_pdl=False
    )
    wo_on = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, rows, sk, 4, use_pdl=True
    )

    poison = lambda: (mla_mid.zero_(), out.zero_())
    snap = lambda: (mla_mid, out)

    prev_env = {
        k: os.environ.get(k)
        for k in (
            "B12X_SM120_CONSUMER_PDL",
            "B12X_MLA_DECODE_PDL",
            "B12X_MLA_MERGE_PDL",
        )
    }
    try:
        os.environ.pop("B12X_MLA_DECODE_PDL", None)
        os.environ.pop("B12X_MLA_MERGE_PDL", None)
        os.environ["B12X_SM120_CONSUMER_PDL"] = "0"
        off_us, snap_off = _capture_and_time_graph(
            lambda: (
                mla_kernel.run_unified_decode(out=mla_mid, **mla_kwargs),
                wo_off(
                    mla_mid.view(rows, groups, width),
                    pos,
                    cs_cache,
                    wa,
                    sa,
                    out,
                    wo_sc,
                    wo_fl,
                    None,
                ),
            ),
            poison_fn=poison,
            snapshot_fn=snap,
            device=device,
            repeats=repeats,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
        )

        os.environ["B12X_SM120_CONSUMER_PDL"] = "1"
        on_us, snap_on = _capture_and_time_graph(
            lambda: (
                mla_kernel.run_unified_decode(out=mla_mid, **mla_kwargs),
                wo_on(
                    mla_mid.view(rows, groups, width),
                    pos,
                    cs_cache,
                    wa,
                    sa,
                    out,
                    wo_sc,
                    wo_fl,
                    None,
                ),
            ),
            poison_fn=poison,
            snapshot_fn=snap,
            device=device,
            repeats=repeats,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
        )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return BenchResult(
        chain=spec.chain,
        m_rows=spec.m_rows,
        description=spec.description,
        pdl_off_us=off_us,
        pdl_on_us=on_us,
        bit_exact=_snapshots_bit_exact(snap_off, snap_on),
    )


def _run_bf16_dual_chain(
    spec: BenchSpec,
    *,
    device: torch.device,
    ordinal: int,
    repeats: int,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> BenchResult:
    from b12x.gemm.bf16_gemv._dual_tc import (
        compile_dual_tc_projection,
        dual_tc_flags_numel,
        dual_tc_scratch_numel,
    )
    from b12x.gemm.bf16_gemv._tensor_core import (
        compile_tc_projection,
        tc_splitk_flags_bytes,
        tc_splitk_scratch_bytes,
    )

    m, k, n_a, n_b, n_out, sk = spec.m_rows, 2048, 2048, 256, 512, 2
    gen = torch.Generator(device="cpu").manual_seed(600 + m)
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wa = (torch.randn((n_a, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wb = (torch.randn((n_b, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wc = (torch.randn((n_out, n_a), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    d_sc = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, sk), dtype=torch.float32, device=device
    )
    d_fl = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    t_sc = torch.empty(
        tc_splitk_scratch_bytes(m, n_out, sk) // 4, dtype=torch.float32, device=device
    )
    t_fl = torch.zeros(
        tc_splitk_flags_bytes(n_out, sk) // 4, dtype=torch.uint32, device=device
    )
    oa = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob = torch.empty((m, n_b), dtype=torch.float32, device=device)
    out = torch.empty((m, n_out), dtype=torch.bfloat16, device=device)

    d_off = compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=False)
    d_on = compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=True)
    t_off = compile_tc_projection(ordinal, m, sk, n_out, n_a, "bfloat16", use_pdl=False)
    t_on = compile_tc_projection(ordinal, m, sk, n_out, n_a, "bfloat16", use_pdl=True)

    poison = lambda: (oa.zero_(), ob.zero_(), out.zero_())
    snap = lambda: (oa, ob, out)
    off_us, snap_off = _capture_and_time_graph(
        lambda: (
            d_off(x, wa, wb, oa, ob, scratch=d_sc, flags=d_fl),
            t_off(oa, wc, out, scratch=t_sc, flags=t_fl),
        ),
        poison_fn=poison,
        snapshot_fn=snap,
        device=device,
        repeats=repeats,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
    )
    on_us, snap_on = _capture_and_time_graph(
        lambda: (
            d_on(x, wa, wb, oa, ob, scratch=d_sc, flags=d_fl),
            t_on(oa, wc, out, scratch=t_sc, flags=t_fl),
        ),
        poison_fn=poison,
        snapshot_fn=snap,
        device=device,
        repeats=repeats,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
    )
    return BenchResult(
        chain=spec.chain,
        m_rows=spec.m_rows,
        description=spec.description,
        pdl_off_us=off_us,
        pdl_on_us=on_us,
        bit_exact=_snapshots_bit_exact(snap_off, snap_on),
    )


def _run_paged_kv_chain(
    spec: BenchSpec,
    *,
    device: torch.device,
    ordinal: int,
    repeats: int,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> BenchResult:
    """Data-dependent producer->consumer chain: paged_kv_write(bf16) -> bf16_tc_gemv(k_cache)."""
    from b12x.attention import paged_kv_write
    from b12x.gemm.bf16_gemv._tensor_core import (
        compile_tc_projection,
        tc_splitk_flags_bytes,
        tc_splitk_scratch_bytes,
    )
    from b12x.preparation import PreparedCall, PreparationSession

    m, num_kv_heads, head_dim = spec.m_rows, 8, 128
    page_size = max(16, m)
    num_pages = 2
    k_flat = num_kv_heads * head_dim  # 1024
    n_out, sk = 512, 2
    gen = torch.Generator(device="cpu").manual_seed(700 + m)
    key = (torch.randn((m, num_kv_heads, head_dim), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    value = (torch.randn((m, num_kv_heads, head_dim), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    slots = torch.arange(m, dtype=torch.int64, device=device)
    k_cache = torch.zeros(
        (num_pages, page_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    w = (torch.randn((n_out, k_flat), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    t_sc = torch.empty(
        tc_splitk_scratch_bytes(m, n_out, sk) // 4, dtype=torch.float32, device=device
    )
    t_fl = torch.zeros(
        tc_splitk_flags_bytes(n_out, sk) // 4, dtype=torch.uint32, device=device
    )
    out = torch.empty((m, n_out), dtype=torch.bfloat16, device=device)

    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=device,
            kv_dtype="bfloat16",
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            page_size=page_size,
        )
    )
    kv_args = dict(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slots,
    )
    t_off = compile_tc_projection(
        ordinal, m, sk, n_out, k_flat, "bfloat16", use_pdl=False
    )
    t_on = compile_tc_projection(
        ordinal, m, sk, n_out, k_flat, "bfloat16", use_pdl=True
    )

    # Keep PreparationSession open across capture, replay, sync, and graph teardown.
    with PreparationSession(device=device, autotune=False) as sess:
        kv_plan = sess.prepare(
            (
                decl.request(
                    name="kv_bf16",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.run(**kv_args)),
                ),
            )
        ).plans["kv_bf16"]

        k_rows = k_cache[0, :m].view(m, k_flat)
        poison = lambda: (k_cache.zero_(), v_cache.zero_(), out.zero_())
        snap = lambda: (k_cache, v_cache, out)

        off_us, snap_off = _capture_and_time_graph(
            lambda: (
                paged_kv_write.run(kv_plan, **kv_args),
                t_off(k_rows, w, out, scratch=t_sc, flags=t_fl),
            ),
            poison_fn=poison,
            snapshot_fn=snap,
            device=device,
            repeats=repeats,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
        )
        on_us, snap_on = _capture_and_time_graph(
            lambda: (
                paged_kv_write.run(kv_plan, **kv_args),
                t_on(k_rows, w, out, scratch=t_sc, flags=t_fl),
            ),
            poison_fn=poison,
            snapshot_fn=snap,
            device=device,
            repeats=repeats,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
        )
    return BenchResult(
        chain=spec.chain,
        m_rows=spec.m_rows,
        description=spec.description,
        pdl_off_us=off_us,
        pdl_on_us=on_us,
        bit_exact=_snapshots_bit_exact(snap_off, snap_on),
    )


def _run_mxfp8_rhs_prefetch_ab(
    spec: BenchSpec,
    *,
    device: torch.device,
    ordinal: int,
    repeats: int,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> BenchResult:
    """Paired A/B of rhs_prefetch_ready=False vs True under consumer PDL with immutable RHS."""
    from b12x._lib.compile_plan import load_programs
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import compile_mxfp8_tc_gemv
    from b12x.norm.mhc._split_lagged import compile_cluster_post_y_norm

    m, n, k = spec.m_rows, spec.out_features, 5120
    gen = torch.Generator(device="cpu").manual_seed(800 + m * 31 + n)
    x = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    residual = (torch.randn((m, 4, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    prev_post = torch.rand((m, 4), generator=gen, dtype=torch.float32).to(device)
    prev_comb = torch.softmax(
        torch.randn((m, 4, 4), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)
    pre_mix = torch.softmax(
        torch.randn((m, 4), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)
    norm_w = (torch.randn((k,), generator=gen) * 0.2 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    res_out = torch.empty_like(residual)
    y_norm = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    w, s = _make_mxfp8_weight(n, k, device, seed=901 + m * 17 + n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    producer = compile_cluster_post_y_norm(
        ordinal, k, False, 1e-20, torch.bfloat16, use_pdl=True
    )
    gemv_off = compile_mxfp8_tc_gemv(
        ordinal, n, k, k, m, 1, 4, 16, use_pdl=True, rhs_prefetch_ready=False
    )
    gemv_on = compile_mxfp8_tc_gemv(
        ordinal, n, k, k, m, 1, 4, 16, use_pdl=True, rhs_prefetch_ready=True
    )
    load_programs(producer)
    load_programs(gemv_off)
    load_programs(gemv_on)

    poison = lambda: (res_out.zero_(), y_norm.zero_(), out.zero_())
    snap = lambda: (res_out, y_norm, out)
    off_us, snap_off = _capture_and_time_graph(
        lambda: (
            producer(
                x, residual, prev_post, prev_comb, pre_mix, norm_w, res_out, y_norm
            ),
            gemv_off(y_norm, w, s, out, None, None, None),
        ),
        poison_fn=poison,
        snapshot_fn=snap,
        device=device,
        repeats=repeats,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
    )
    on_us, snap_on = _capture_and_time_graph(
        lambda: (
            producer(
                x, residual, prev_post, prev_comb, pre_mix, norm_w, res_out, y_norm
            ),
            gemv_on(y_norm, w, s, out, None, None, None),
        ),
        poison_fn=poison,
        snapshot_fn=snap,
        device=device,
        repeats=repeats,
        warmup=warmup,
        iters=iters,
        flush_l2=flush_l2,
    )
    return BenchResult(
        chain=spec.chain,
        m_rows=spec.m_rows,
        description=spec.description,
        pdl_off_us=off_us,
        pdl_on_us=on_us,
        bit_exact=_snapshots_bit_exact(snap_off, snap_on),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chains",
        default="mxfp8_chain,mla_wo_chain,bf16_dual_chain,paged_kv_chain",
        help="Comma-separated list of chained producer->consumer benchmarks.",
    )
    parser.add_argument(
        "--m-values",
        default="1,4,16,64",
        help="Comma-separated decode batch sizes M.",
    )
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--flush-l2", action="store_true")
    parser.add_argument(
        "--rhs-prefetch-ready",
        action="store_true",
        help="Opt mxfp8_chain into rhs_prefetch_ready=True (immutable pre-populated weights).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.repeats < 1 or args.iters < 1 or args.warmup < 0:
        print(
            "ERROR: require --repeats >= 1, --iters >= 1, --warmup >= 0",
            file=sys.stderr,
        )
        return 2

    chains = tuple(c.strip() for c in args.chains.split(",") if c.strip())
    m_values = tuple(int(x.strip()) for x in args.m_values.split(",") if x.strip())
    specs = build_benchmark_matrix(chains, m_values)
    if not specs:
        print(
            "ERROR: benchmark matrix is empty for given --chains/--m-values",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        print(
            f"SM120 Consumer-PDL Chained Benchmark dry-run ({len(specs)} cases, "
            f"repeats={args.repeats}, iters={args.iters}, flush_l2={args.flush_l2}):"
        )
        for s in specs:
            print(f"  - [{s.chain:16s}] {s.description}")
        return 0

    if not torch.cuda.is_available():
        print("ERROR: CUDA device required (use --dry-run on CPU)", file=sys.stderr)
        return 1
    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    major, minor = torch.cuda.get_device_capability(ordinal)
    if major < 12:
        print(
            f"ERROR: SM120+ device required, found SM{major}{minor}",
            file=sys.stderr,
        )
        return 1
    print(
        f"Device: {torch.cuda.get_device_name(ordinal)} (SM{major}{minor}), "
        f"repeats={args.repeats}, iters={args.iters}, flush_l2={args.flush_l2}"
    )

    runners = {
        "mxfp8_chain": lambda spec, **kw: _run_mxfp8_chain(
            spec, rhs_prefetch_ready=args.rhs_prefetch_ready, **kw
        ),
        "mla_wo_chain": _run_mla_wo_chain,
        "bf16_dual_chain": _run_bf16_dual_chain,
        "paged_kv_chain": _run_paged_kv_chain,
        "mxfp8_rhs_prefetch_ab": _run_mxfp8_rhs_prefetch_ab,
    }
    results: list[BenchResult] = []
    for spec in specs:
        res = runners[spec.chain](
            spec,
            device=device,
            ordinal=ordinal,
            repeats=args.repeats,
            warmup=args.warmup,
            iters=args.iters,
            flush_l2=args.flush_l2,
        )
        results.append(res)
        if not res.bit_exact:
            raise RuntimeError(
                f"Post-replay 0-ULP parity mismatch in {spec.chain} M={spec.m_rows}"
            )

    col_a, col_b = (
        ("Pref=0 (us)", "Pref=1 (us)")
        if chains == ("mxfp8_rhs_prefetch_ab",)
        else ("Base (us)", "Cand (us)")
        if "mxfp8_rhs_prefetch_ab" in chains
        else ("PDL=0 (us)", "PDL=1 (us)")
    )
    print(
        f"\n{'Chain':21s} {'M':>4s} {col_a:>12s} {col_b:>12s} "
        f"{'Speedup':>9s} {'0-ULP':>7s}  Description"
    )
    print("-" * 101)
    for r in results:
        print(
            f"{r.chain:21s} {r.m_rows:4d} {r.pdl_off_us:12.2f} {r.pdl_on_us:12.2f} "
            f"{r.speedup:8.2f}x {str(r.bit_exact):>7s}  {r.description}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
