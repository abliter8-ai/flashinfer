"""Launch work, arch gating, and CUDA replay coverage for SM120/SM121 ragged relative prefill."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    ("major", "minor", "expected_ragged", "expected_localized"),
    [
        (12, 0, True, False),
        (12, 1, True, True),
        (12, 2, False, False),
        (8, 9, False, False),
    ],
)
def test_ragged_grid_arch_gating(
    monkeypatch, major, minor, expected_ragged, expected_localized
):
    """Enable ragged launch on SM120/SM121 and localized merge-path scheduling only on SM121."""
    from cutlass.cutlass_dsl import BaseDSL

    from b12x.attention.relative_prefill import _kernel as rk

    fake_dsl = SimpleNamespace(
        get_arch_enum=lambda: SimpleNamespace(major=major, minor=minor)
    )
    monkeypatch.setattr(BaseDSL, "_get_dsl", classmethod(lambda cls: fake_dsl))
    assert rk._use_ragged_grid() is expected_ragged
    assert rk._use_localized_ragged_grid() is expected_localized


@pytest.mark.parametrize(
    ("gpu_arch", "sm_count", "batch", "split_kv", "grouped", "num_stages"),
    [
        ("sm_120a", 188, 64, True, True, 3),
        ("sm_121a", 48, 64, True, True, 3),
        ("sm_121a", 48, 64, False, False, 4),
        ("sm_121a", 48, 1, False, False, 4),
        ("sm_121a", 48, 1, True, True, 3),
    ],
)
def test_ragged_prefill_launch_budget(
    monkeypatch, gpu_arch, sm_count, batch, split_kv, grouped, num_stages
):
    """Observe the actual launch grid during offline lowering for SM120 and SM121."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import CompilerDiagnosticError
    from cutlass.cutlass_dsl.cutlass import KernelLauncher

    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill._tuning import (
        RelativePrefillConfig,
        RelativePrefillQuery,
    )

    capacity = 4096
    query = RelativePrefillQuery(
        num_q_heads=24,
        num_kv_heads=8,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=batch,
        max_total_q=capacity,
        sm_count=sm_count,
    )
    cfg = RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=grouped,
        stage_rows=64,
        bn_sub=64,
        num_stages=num_stages,
        split_kv=split_kv,
        max_splits=2 if split_kv else 1,
        min_stages_per_split=16,
    )
    heads = query.num_kv_heads if cfg.grouped else query.num_q_heads
    grids = []
    launch = KernelLauncher.launch

    def observe(self, *args, **kwargs):
        grids.append(tuple(cutlass.Int32(x).value for x in kwargs["grid"]))
        return launch(self, *args, **kwargs)

    monkeypatch.setattr(KernelLauncher, "launch", observe)
    # Fix only the dimensions used to form the grid, keeping data strides dynamic.
    sizes = {("q", 0): capacity, ("lengths", 0): batch, ("lse_part", 2): cfg.max_splits}
    operands = []
    for name, rank, dtype, align in prep._FORWARD_OPERANDS:
        shape = tuple(sizes.get((name, i), cute.sym_int(32)) for i in range(rank))
        strides = tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,)
        operands.append(
            cute.runtime.make_fake_tensor(dtype, shape, strides, assumed_align=align)
        )
    try:
        cute.compile(
            prep._forward_kernel(query, cfg),
            *operands,
            cutlass.Float32(1.0),
            cute.runtime.make_fake_stream(),
            options=f"--gpu-arch={gpu_arch}",
            no_jit_engine=True,
        )
    except CompilerDiagnosticError as exc:
        # CPU-only CI bundles cu12 ptxas, which rejects CUDA 13 SM12x FP8 cvt
        # instructions after tracing has already emitted the lowered grid.
        if (
            torch.cuda.is_available()
            or exc.backend != "ptxas"
            or "Unexpected instruction types specified for \x27cvt\x27"
            not in exc.ptxas_error
            or not grids
        ):
            raise
    slots = batch + (capacity - 1) // cfg.q_tile_tokens
    (grid,) = grids
    expected_total = slots * heads * cfg.max_splits
    assert math.prod(grid) == expected_total
    if gpu_arch == "sm_120a":
        assert grid == (slots, heads, cfg.max_splits)
    elif split_kv or batch > 1:
        assert grid == (expected_total, 1, 1)
    else:
        assert grid == (slots, heads, 1)


def _require_sm12x_cuda() -> torch.device:
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires SM120 or SM121")
    return torch.device("cuda", torch.cuda.current_device())


def _batched_relative_prefill_fp32_ref(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Independent FP32 reference for paged batched relative prefill with fused gate-sink."""
    total_cap, num_q_heads, head_dim = q.shape
    page_size, num_kv_heads = k_cache.shape[1], k_cache.shape[2]
    group_size = num_q_heads // num_kv_heads
    rel_extent = bias.shape[2]
    num_reqs = lengths.shape[0]
    ref = torch.zeros(
        (total_cap, num_q_heads, head_dim), dtype=torch.float32, device=q.device
    )
    for r in range(num_reqs):
        q_start = int(cu_seqlens_q[r].item())
        q_end = int(cu_seqlens_q[r + 1].item())
        qo_len = q_end - q_start
        if qo_len <= 0:
            continue
        kv_len = int(lengths[r].item())
        start = kv_len - qo_len
        n_pages = (kv_len + page_size - 1) // page_size
        pages = page_table[r, :n_pages].long()
        k_req = (
            k_cache[pages]
            .reshape(n_pages * page_size, num_kv_heads, head_dim)[:kv_len]
            .float()
            .repeat_interleave(group_size, dim=1)
        )
        v_req = (
            v_cache[pages]
            .reshape(n_pages * page_size, num_kv_heads, head_dim)[:kv_len]
            .float()
            .repeat_interleave(group_size, dim=1)
        )
        q_req = q[q_start:q_end].float()
        scores = torch.einsum("ihd,jhd->hij", q_req, k_req) * scale
        q_pos = torch.arange(start, start + qo_len, device=q.device)
        k_pos = torch.arange(kv_len, device=q.device)
        dist = q_pos[:, None] - k_pos[None, :]
        inside = (dist >= 0) & (dist < rel_extent)
        rel_req = bias[q_start:q_end].float().permute(1, 0, 2)
        gathered = rel_req.gather(
            2, dist.clamp(0, rel_extent - 1).expand(num_q_heads, qo_len, kv_len)
        )
        scores = scores + torch.where(inside, gathered, 0.0)
        scores = scores.masked_fill(dist < 0, float("-inf"))
        sink_req = (
            sink[0:1].expand(qo_len, num_q_heads)
            if sink.shape[0] == 1
            else sink[q_start:q_end]
        )
        logits = torch.cat([scores, sink_req.float().t().unsqueeze(-1)], dim=-1)
        probs = torch.softmax(logits, dim=-1)[..., :-1]
        out_req = torch.einsum("hij,jhd->ihd", probs, v_req) * torch.sigmoid(
            gate[q_start:q_end].float()
        )
        ref[q_start:q_end] = out_req
    return ref


@pytest.mark.parametrize("window,split", [(0, False), (0, True), (256, False)])
def test_ragged_prefill_replay(window, split):
    """Shift empty requests and unaligned tails across tile cuts on the same graph."""
    device = _require_sm12x_cuda()
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    batch, capacity, heads, dim = 6, 256, 2, 128
    q = torch.zeros((capacity, heads, dim), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q)
    shape = (batch, window + capacity, 1, dim)
    k = torch.zeros(shape, dtype=torch.float8_e4m3fn, device=device)
    v = torch.randn(shape, device=device).to(k.dtype)
    pages = torch.arange(batch, device=device, dtype=torch.int32)[:, None]
    lengths = torch.zeros(batch, dtype=torch.int32, device=device)
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    inputs = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=pages,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=torch.zeros_like(q),
        gate=torch.zeros_like(q),
        sink=q[0, :, 0].contiguous(),
        gated=out,
    )
    cfg = rp.RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=not window,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=split,
        max_splits=3 if split else 1,
        min_stages_per_split=1,
    )
    caps = rp.Caps(
        device=device,
        num_q_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        page_size=capacity,
        rel_extent=dim,
        max_batch=batch,
        max_total_q=capacity,
        window_left=window - 1,
    )
    plan = rp.plan(caps, override=cfg)

    def prepare(state):
        specs = scratch_specs(state.query, state.config, device)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = state.bind(plan=plan, scratch=scratch, **inputs)
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(binding,)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="ragged", prepare_call=prepare),))
        scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        ]
        binding = rp.bind(plan, scratch=scratch, **inputs)
        rp.run(binding)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rp.run(binding)
        for sizes in ((0, 1, 130, 64, 0, 7), (64, 0, 1, 129, 0, 0), (0,) * batch):
            lengths.copy_(torch.tensor(sizes, device=device, dtype=torch.int32))
            cu[1:].copy_(lengths.cumsum(0))
            pages.copy_(pages.flip(0))
            out.fill_(float("nan"))
            graph.replay()
            # Equal logits including one sink, and a gate of 1/2.
            ref = torch.zeros_like(out, dtype=torch.float32)
            start = 0
            for r, n in enumerate(sizes):
                page = r if window else int(pages[r, 0])
                values = v[page, window : window + n].float()
                denom = 2 * torch.arange(2, n + 2, device=device)[:, None, None]
                ref[start : start + n] = values.cumsum(0) / denom
                start += n
            torch.testing.assert_close(
                out[:start].float(), ref[:start], rtol=0.01, atol=0.002
            )
            assert torch.count_nonzero(out[start:]) == 0


def _make_batched_patterns(num_reqs: int, capacity: int) -> list[list[int]]:
    if num_reqs == 1:
        return [[capacity], [min(65, capacity)], [0]]
    p1 = [0] * num_reqs
    rem = capacity
    # Mix empty requests, aligned 64-token requests, and unaligned tile-crossing requests.
    seeds = (0, 1, 64, 65, 130, 0, 17, 63)
    for r in range(num_reqs):
        take = min(rem, seeds[r % len(seeds)])
        p1[r] = take
        rem -= take
    p2 = [0] * num_reqs
    rem = max(0, capacity - 37)
    for r in range(num_reqs):
        if r % 3 == 0:
            continue
        take = min(rem, max(1, (capacity // num_reqs) + (r % 5) - 2))
        p2[r] = take
        rem -= take
    return [p1, p2, [0] * num_reqs]


@pytest.mark.parametrize("num_reqs", [1, 4, 16, 32, 64])
@pytest.mark.parametrize("split_kv", [False, True])
def test_ragged_prefill_batched_fp32_parity_and_cudagraph_replay(num_reqs, split_kv):
    """Verify non-trivial batched ragged prefill vs FP32 reference across CUDAGraph replays."""
    device = _require_sm12x_cuda()
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    num_q_heads, num_kv_heads, head_dim, page_size, rel_extent = 6, 2, 128, 128, 256
    capacity = max(256, num_reqs * 16)
    history = 128
    max_pages = (capacity + history + page_size - 1) // page_size
    total_pages = num_reqs * max_pages
    scale = head_dim**-0.5

    gen = torch.Generator(device=device).manual_seed(
        1000 + num_reqs * 10 + int(split_kv)
    )
    q = (
        torch.randn(
            (capacity, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    k_cache = (
        torch.randn(
            (total_pages, page_size, num_kv_heads, head_dim),
            device=device,
            generator=gen,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    v_cache = (
        torch.randn(
            (total_pages, page_size, num_kv_heads, head_dim),
            device=device,
            generator=gen,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    bias = (
        torch.randn(
            (capacity, num_q_heads, rel_extent),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.1
    )
    gate = (
        torch.randn(
            (capacity, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    sink = (
        torch.randn(
            (1, num_q_heads), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.5
    )
    out = torch.empty_like(q)

    page_table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        num_reqs, max_pages
    )
    lengths = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    inputs = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out,
        softmax_scale=scale,
    )

    cfg = rp.RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=split_kv,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=split_kv,
        max_splits=3 if split_kv else 1,
        min_stages_per_split=1,
    )
    caps = rp.Caps(
        device=device,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        rel_extent=rel_extent,
        max_batch=num_reqs,
        max_total_q=capacity,
    )
    plan = rp.plan(caps, override=cfg)

    def prepare(state):
        specs = scratch_specs(state.query, state.config, device)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = state.bind(plan=plan, scratch=scratch, **inputs)
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(binding,)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="batched_ragged", prepare_call=prepare),))
        scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        ]
        binding = rp.bind(plan, scratch=scratch, **inputs)
        rp.run(binding)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rp.run(binding)

        for step, q_lens in enumerate(_make_batched_patterns(num_reqs, capacity)):
            kv_lens = [(ql + history) if ql > 0 else 0 for ql in q_lens]
            lengths.copy_(torch.tensor(kv_lens, device=device, dtype=torch.int32))
            q_lens_t = torch.tensor(q_lens, device=device, dtype=torch.int32)
            cu[1:].copy_(q_lens_t.cumsum(0))
            if step % 2 == 1:
                page_table.copy_(page_table.flip(0))
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            total_live = sum(q_lens)
            ref = _batched_relative_prefill_fp32_ref(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                scale=scale,
            )
            if total_live > 0:
                torch.testing.assert_close(
                    out[:total_live].float(),
                    ref[:total_live],
                    rtol=2e-2,
                    atol=2.5e-2,
                )
            assert torch.count_nonzero(out[total_live:]) == 0


@pytest.mark.parametrize("split_kv", [False, True])
def test_ragged_prefill_limit_active_sm_count_40(split_kv):
    """Verify batched ragged relative prefill parity and CUDAGraph replay under 40-SM clamp."""
    device = _require_sm12x_cuda()
    if torch.cuda.get_device_properties(device).multi_processor_count < 40:
        pytest.skip("requires at least 40 SMs")
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    num_reqs, capacity, num_q_heads, num_kv_heads, head_dim = 16, 512, 6, 2, 128
    page_size, rel_extent, history = 128, 256, 128
    max_pages = (capacity + history + page_size - 1) // page_size
    total_pages = num_reqs * max_pages
    scale = head_dim**-0.5

    gen = torch.Generator(device=device).manual_seed(4040 + int(split_kv))
    q = (
        torch.randn(
            (capacity, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    k_cache = (
        torch.randn(
            (total_pages, page_size, num_kv_heads, head_dim),
            device=device,
            generator=gen,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    v_cache = (
        torch.randn(
            (total_pages, page_size, num_kv_heads, head_dim),
            device=device,
            generator=gen,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    bias = (
        torch.randn(
            (capacity, num_q_heads, rel_extent),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.1
    )
    gate = (
        torch.randn(
            (capacity, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    sink = (
        torch.randn(
            (1, num_q_heads), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.5
    )
    out = torch.empty_like(q)
    page_table = torch.arange(total_pages, device=device, dtype=torch.int32).view(
        num_reqs, max_pages
    )
    q_lens = [0, 65, 130, 0, 64, 1, 17, 63, 0, 32, 19, 0, 48, 12, 0, 29]
    assert sum(q_lens) < capacity
    kv_lens = [(ql + history) if ql > 0 else 0 for ql in q_lens]
    lengths = torch.tensor(kv_lens, device=device, dtype=torch.int32)
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    cu[1:].copy_(torch.tensor(q_lens, device=device, dtype=torch.int32).cumsum(0))
    inputs = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=out,
        softmax_scale=scale,
    )

    cfg = rp.RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=split_kv,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        min_stages_per_split=1,
    )
    caps = rp.Caps(
        device=device,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        rel_extent=rel_extent,
        max_batch=num_reqs,
        max_total_q=capacity,
    )

    with limit_active_sm_count(40, device=device.index):
        plan = rp.plan(caps, override=cfg)

        def prepare(state):
            specs = scratch_specs(state.query, state.config, device)
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs
            ]
            binding = state.bind(plan=plan, scratch=scratch, **inputs)
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(binding,)
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare((plan.request(name="ragged_40sm", prepare_call=prepare),))
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            ]
            binding = rp.bind(plan, scratch=scratch, **inputs)
            rp.run(binding)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                rp.run(binding)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            total_live = sum(q_lens)
            ref = _batched_relative_prefill_fp32_ref(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                scale=scale,
            )
            torch.testing.assert_close(
                out[:total_live].float(), ref[:total_live], rtol=2e-2, atol=2.5e-2
            )
            assert torch.count_nonzero(out[total_live:]) == 0
