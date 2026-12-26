"""CPU schedule/config tests and CUDA parity/graph-replay/cubin tests for ballot-compacted CSF mode=2."""

from __future__ import annotations

from contextlib import contextmanager
import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.quant import nvfp4_csf
from b12x._lib.quant.nvfp4_csf import (
    _Pair,
    _mode2_ballot_grid_y,
    compile_nvfp4_csf_pair,
    decode_nvfp4_csf_pair,
)
from b12x.moe.fused_moe import _token_outer
from ..conftest import require_b12x


def _make_csf_experts(
    E: int, K: int = 5120, N: int = 2304, seed: int = 42, device=None
):
    from b12x.moe import fused_moe

    device = torch.device("cuda") if device is None else device
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_fp4 = torch.randint(
        0, 256, (E, 2 * N, K // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2_fp4 = torch.randint(
        0, 256, (E, K, N // 2), dtype=torch.uint8, device=device, generator=gen
    )

    def _make_scales(shape):
        base = torch.randint(
            120,
            130,
            (shape[0], shape[1], 1),
            dtype=torch.int32,
            device=device,
            generator=gen,
        )
        r = torch.rand(shape, device=device, generator=gen)
        return (
            torch.where(r < 0.45, base, torch.where(r < 0.90, base + 1, base + 3))
            .to(torch.uint8)
            .view(torch.float8_e8m0fnu)
        )

    w1_s = _make_scales((E, 2 * N, K // 32))
    w2_s = _make_scales((E, K, N // 32))
    one = torch.ones((E,), dtype=torch.float32, device=device)
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=N
        ),
        constraints=fused_moe.WeightPlanConstraints(scale_compression="csf"),
    )
    return fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4,
            w2=w2_fp4,
            w13_block_scales=w1_s,
            w2_block_scales=w2_s,
            w13_global_scales=one,
            w2_global_scales=one,
        ),
        scale_scratch=(torch.empty_like(w1_s), torch.empty_like(w2_s)),
    )


@contextmanager
def _prepare_decoder(experts, routes: int):
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    device = experts.w1_blockscale.device
    splan = fused_moe.plan_scale_expansion(
        experts, routes=routes, ids_dtype=torch.int32
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                splan.request(
                    name="s", prepare_call=lambda _s: PreparedCall(run=lambda: None)
                ),
            )
        )
        active = torch.zeros(
            experts.w1_blockscale.shape[0], dtype=torch.int32, device=device
        )
        yield splan._prepared.state.decoder(active)


def test_mode2_grid_y_helpers():
    assert not hasattr(nvfp4_csf, "_mode2_ballot_default_grid_y")
    # Omitting route_count defaults to full-expert 1D bypass.
    assert _mode2_ballot_grid_y(32) == 32
    assert _mode2_ballot_grid_y(96) == 96
    assert _mode2_ballot_grid_y(384) == 384
    # E <= 128 sparse compaction and dense 1D bypass (> experts).
    assert _mode2_ballot_grid_y(32, 12) == 4
    assert _mode2_ballot_grid_y(32, 16) == 4
    assert _mode2_ballot_grid_y(32, 32) == 8
    assert _mode2_ballot_grid_y(32, 96) == 32
    assert _mode2_ballot_grid_y(32, 192) == 32
    assert _mode2_ballot_grid_y(96, 24) == 12
    assert _mode2_ballot_grid_y(96, 48) == 12
    assert _mode2_ballot_grid_y(96, 96) == 24
    assert _mode2_ballot_grid_y(96, 192) == 96
    assert _mode2_ballot_grid_y(96, 288) == 96
    assert _mode2_ballot_grid_y(96, 384) == 96
    # E > 128 sparse compaction and dense 1D bypass (> experts // 4).
    assert _mode2_ballot_grid_y(256, 32) == 10
    assert _mode2_ballot_grid_y(256, 64) == 21
    assert _mode2_ballot_grid_y(256, 128) == 256
    assert _mode2_ballot_grid_y(256, 512) == 256
    assert _mode2_ballot_grid_y(384, 24) == 16
    assert _mode2_ballot_grid_y(384, 64) == 16
    assert _mode2_ballot_grid_y(384, 96) == 32
    assert _mode2_ballot_grid_y(384, 192) == 384
    assert _mode2_ballot_grid_y(384, 768) == 384
    assert _mode2_ballot_grid_y(384, 1536) == 384
    for experts in (1, 16, 32, 96, 128, 256, 384, 1024):
        assert 1 <= _mode2_ballot_grid_y(experts) <= experts
        prev = 1
        for routes in (1, 16, 32, 64, 96, 192, 512, 2048):
            gy = _mode2_ballot_grid_y(experts, routes)
            assert prev <= gy <= experts
            prev = gy


@pytest.mark.parametrize("tokens,expected_gy", [(16, 24), (32, 96)])
def test_token_outer_mode2_forwards_ballot_grid_y(monkeypatch, tokens, expected_gy):
    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *args, **kwargs: None

    decode_calls = []
    monkeypatch.setattr(
        _token_outer,
        "decode_nvfp4_csf_pair",
        lambda *args, **kwargs: decode_calls.append((args, kwargs)),
    )
    noop = _NoopKernel()
    query = _token_outer.Query(
        tokens=tokens,
        top_k=6,
        experts=96,
        hidden=256,
        intermediate=128,
        dtype="bfloat16",
        activation="silu",
        gate_first=True,
        limit=None,
        alpha=1.0,
        beta=0.0,
        clamp_after=False,
    )
    config = _token_outer.Config(fuse_routing=False, fuse_tasks=False)
    w_scale = torch.empty((1,), dtype=torch.uint8)
    impl = SimpleNamespace(
        w1_fp4=None,
        w1_blockscale=w_scale,
        w1_alphas=None,
        w2_fp4=None,
        w2_blockscale=w_scale,
        w2_alphas=None,
    )
    decoder = SimpleNamespace(
        first="first", second="second", direct_routes=False, programs=("prog0",)
    )
    state = _token_outer.State(
        experts=SimpleNamespace(_impl=impl),
        query=query,
        config=config,
        programs=(
            (noop, noop),
            noop,
            (noop, noop),
            noop,
            (noop, noop),
            (noop, noop),
            None,
        ),
        scale_decoder=decoder,
    )
    views = {
        key: None
        for key in (
            "counts",
            "task_expert",
            "task_begin",
            "input",
            "input_sf",
            "input_outer",
            "rows",
            "valid",
            "intermediate",
            "intermediate_q",
            "intermediate_sf",
            "intermediate_outer",
            "routes",
        )
    }
    binding = _token_outer.TokenOuterBinding(
        state=state,
        a=torch.empty((tokens, 256), dtype=torch.bfloat16),
        topk_weights=torch.empty((tokens, 6), dtype=torch.float32),
        topk_ids=torch.empty((tokens, 6), dtype=torch.int32),
        output=torch.empty((tokens, 256), dtype=torch.bfloat16),
        views=views,
    )
    binding.run()
    assert len(decode_calls) == 1
    _args, kwargs = decode_calls[0]
    assert kwargs["mode"] == 2
    assert kwargs["mode2_grid_y"] == expected_gy
    assert kwargs["mode2_grid_y"] == _mode2_ballot_grid_y(96, tokens * 6)


def test_cuda_tests_skip_on_non_sm12x_via_require_b12x(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    with pytest.raises(pytest.skip.Exception, match="SM12x"):
        test_mode2_ballot_exact_parity_and_barriers(
            32, 4096, 2048, 8, True, torch.int32
        )
    with pytest.raises(pytest.skip.Exception, match="SM12x"):
        test_mode2_ballot_cuda_graph_dynamic_replay_and_decoder_e2e()
    with pytest.raises(pytest.skip.Exception, match="SM12x"):
        test_mode2_ballot_cubin_abi_and_zero_local_spills()


def test_pair_ballot_configuration_guards():
    g1 = (4608, 160, 1, 9, 2304, 160, 96, 8, 1, 3, 2)
    g2 = (5120, 72, 1, 9, 5120, 72, 96, 8, 1, 3, 1)

    compact = _Pair(
        g1, g2, indexed=False, fuse_tasks=False, packed_routes=None, mapped=False
    )
    assert compact.ballot_mode2 is True
    assert compact.ballot_experts == 96
    assert compact.ballot_words == 3
    assert compact.ballot_min_grid_y == 6
    assert compact.ballot_default_grid_y == 96

    # Disabled when fuse_tasks, mapped, packed_routes, or split plane_select is active.
    assert _Pair(g1, g2, fuse_tasks=True).ballot_mode2 is False
    assert _Pair(g1, g2, mapped=True).ballot_mode2 is False
    assert _Pair(g1, g2, packed_routes=(64, 96, 64, 64)).ballot_mode2 is False
    assert _Pair(g1, g2, plane_select=1).ballot_mode2 is False
    assert _Pair(g1, g2, plane_select=2).ballot_mode2 is False

    # Disabled for single-expert or > 1024-expert shared-memory ballot limits.
    g1_one = (4608, 160, 1, 9, 2304, 160, 1, 8, 1, 3, 2)
    g2_one = (5120, 72, 1, 9, 5120, 72, 1, 8, 1, 3, 1)
    assert _Pair(g1_one, g2_one).ballot_mode2 is False

    g1_big = (4608, 160, 1, 9, 2304, 160, 1025, 8, 1, 3, 2)
    g2_big = (5120, 72, 1, 9, 5120, 72, 1025, 8, 1, 3, 1)
    assert _Pair(g1_big, g2_big).ballot_mode2 is False

    # Disabled when groups_per_task > 16 (avoids register pressure / stack spills).
    g1_gpt32 = (4608, 160, 1, 9, 2304, 160, 96, 32, 1, 3, 2)
    g2_gpt32 = (5120, 72, 1, 9, 5120, 72, 96, 32, 1, 3, 1)
    assert _Pair(g1_gpt32, g2_gpt32).ballot_mode2 is False

    # Disabled when full-expert grid is too small to benefit from CTA compaction
    # (E=96, K=1024, N=512, gpt=8 -> 12 tasks/expert -> 1,152 total CTAs <= 1,536).
    g1_small = (1024, 32, 1, 9, 512, 32, 96, 8, 1, 3, 2)
    g2_small = (1024, 16, 1, 9, 1024, 16, 96, 8, 1, 3, 1)
    small = _Pair(g1_small, g2_small)
    assert small.tasks_per_expert == 12
    assert small.ballot_min_grid_y == 128
    assert small.ballot_mode2 is False


def test_decode_pair_custom_op_fake_tracing_accepts_mode2_grid_y():
    with FakeTensorMode():
        sources = [torch.empty((16,), dtype=torch.uint8) for _ in range(8)]
        ids = torch.empty((96,), dtype=torch.int32)
        out13 = torch.empty((96, 16), dtype=torch.uint8)
        out2 = torch.empty((96, 16), dtype=torch.uint8)
        torch.ops.b12x.nvfp4_csf_pair(
            sources,
            ids,
            None,
            out13,
            out2,
            None,
            None,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            96,
            96,
            2,
            0,
            0,
            12,
        )
        # Backward-compatible 19-arg call (cta_cap and mode2_grid_y defaulted).
        torch.ops.b12x.nvfp4_csf_pair(
            sources,
            ids,
            None,
            out13,
            out2,
            None,
            None,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            96,
            96,
            2,
            0,
            0,
        )


def test_offline_ptx_compile_honors_gpu_arch_and_dump_dir(monkeypatch, tmp_path):
    import cutlass.cute as cute

    seen = []

    def _fake_compile(*_args, **kwargs):
        seen.append(kwargs.get("options", ""))
        (tmp_path / "e32" / "stub.ptx").write_text(
            "vote.sync.ballot popc %nctaid.x %nctaid.y"
        )
        return SimpleNamespace(artifacts=SimpleNamespace(PTX=""))

    monkeypatch.setattr(cute, "compile", _fake_compile)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_121a")
    test_mode2_ballot_offline_ptx_contains_ballot_popc_and_dynamic_grid_y(32, tmp_path)
    assert seen == [f"--keep-ptx --gpu-arch sm_121a --dump-dir {tmp_path / 'e32'}"]


@pytest.mark.parametrize("experts", [32, 96])
def test_mode2_ballot_offline_ptx_contains_ballot_popc_and_dynamic_grid_y(
    experts: int, tmp_path
):
    import cutlass
    import cutlass.cute as cute
    from b12x._lib.utils.pointers import make_ptr
    from cuda.bindings import driver as cuda_driver

    arch = os.environ.get("CUTE_DSL_ARCH", "sm_120a")
    out_dir = tmp_path / f"e{experts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plane = (
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int64, 8, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    g1 = (4608, 160, 1, 9, 2304, 160, experts, 8, 1, 3, 2)
    g2 = (5120, 72, 1, 9, 5120, 72, experts, 8, 1, 3, 1)
    compiled = cute.compile(
        _Pair(g1, g2, False, False, None, False),
        *plane,
        *plane,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        1,
        1,
        1,
        1,
        0,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        1,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        0,
        cuda_driver.CUstream(0),
        options=f"--keep-ptx --gpu-arch {arch} --dump-dir {out_dir}",
    )
    ptx = compiled.artifacts.PTX or "\n".join(
        path.read_text() for path in sorted(out_dir.glob("*.ptx"))
    )
    assert "vote.sync.ballot" in ptx
    assert "popc" in ptx
    assert "%nctaid.x" in ptx
    assert "%nctaid.y" in ptx


@pytest.mark.parametrize("E,K,N", [(32, 4096, 2048), (96, 2048, 1024)])
@pytest.mark.parametrize("gpt,se", [(4, True), (8, True), (8, False), (16, True)])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_mode2_ballot_exact_parity_and_barriers(
    E: int, K: int, N: int, gpt: int, se: bool, ids_dtype
):
    from b12x._lib.quant.csf_blocks import Nvfp4CompactBlockPlane

    device = require_b12x()
    experts = _make_csf_experts(E, K=K, N=N, seed=100 + E, device=device)
    with _prepare_decoder(experts, routes=64 * 6) as dec:
        first = Nvfp4CompactBlockPlane(
            dec.first.scales, groups_per_task=gpt, shared_exceptions=se
        )
        second = Nvfp4CompactBlockPlane(
            dec.second.scales, groups_per_task=gpt, shared_exceptions=se
        )
        assert _Pair(first.geometry, second.geometry).ballot_mode2 is True
        prog = compile_nvfp4_csf_pair(
            first.geometry, second.geometry, ids_dtype == torch.int64
        )

        ref13 = torch.zeros_like(experts.w1_blockscale)
        ref2 = torch.zeros_like(experts.w2_blockscale)
        dummy_ids = torch.zeros(E, dtype=ids_dtype, device=device)
        decode_nvfp4_csf_pair(
            first, second, dummy_ids, ref13, ref2, mode=3, program=prog
        )
        torch.cuda.synchronize()

        out13 = torch.empty_like(ref13)
        out2 = torch.empty_like(ref2)
        bar0 = torch.empty(128, dtype=torch.int32, device=device)
        bar1 = torch.empty(128, dtype=torch.int32, device=device)

        sparse_gy = _mode2_ballot_grid_y(E, E // 4)
        assert sparse_gy < E
        act_counts = [0, 1, 3, 7, 16, E // 2, E - 1, E]
        for act in act_counts:
            mask = torch.zeros(E, dtype=ids_dtype, device=device)
            if act > 0:
                chosen = torch.randperm(E, device=device)[:act]
                # Mix 1s and multi-token counts to verify both bitmap and count inputs.
                mask[chosen] = torch.arange(1, act + 1, dtype=ids_dtype, device=device)
            else:
                chosen = torch.empty(0, dtype=torch.long, device=device)
            active_set = set(chosen.tolist())

            # Exercise both compacted 2D ballot (sparse_gy < E) and 1D bypass (E, 0).
            test_gys = (sparse_gy, E, 0) if act in (0, E) else (sparse_gy, E)
            for gy in test_gys:
                out13.view(torch.uint8).fill_(0xA5)
                out2.view(torch.uint8).fill_(0x5A)
                bar0.fill_(77)
                bar1.fill_(99)

                decode_nvfp4_csf_pair(
                    first,
                    second,
                    mask,
                    out13,
                    out2,
                    mode=2,
                    program=prog,
                    barriers=(bar0, bar1),
                    mode2_grid_y=gy,
                )
                torch.cuda.synchronize()

                assert torch.all(bar0 == 0), (
                    f"barrier_count not reset for E={E}, act={act}, gy={gy}"
                )
                assert torch.all(bar1 == 0), (
                    f"barrier_epoch not reset for E={E}, act={act}, gy={gy}"
                )

                for e in range(E):
                    if e in active_set:
                        ctx = f"E={E}, gpt={gpt}, se={se}, act={act}, gy={gy}, e={e}"
                        assert torch.equal(
                            out13.view(torch.uint8)[e], ref13.view(torch.uint8)[e]
                        ), f"out13 mismatch at {ctx}"
                        assert torch.equal(
                            out2.view(torch.uint8)[e], ref2.view(torch.uint8)[e]
                        ), f"out2 mismatch at {ctx}"
                    else:
                        assert torch.all(out13.view(torch.uint8)[e] == 0xA5), (
                            f"inactive expert {e} clobbered in out13"
                        )
                        assert torch.all(out2.view(torch.uint8)[e] == 0x5A), (
                            f"inactive expert {e} clobbered in out2"
                        )


def test_mode2_ballot_cuda_graph_dynamic_replay_and_decoder_e2e():
    device = require_b12x()
    E = 96
    experts = _make_csf_experts(E, K=2048, N=1024, seed=7, device=device)
    with _prepare_decoder(experts, routes=64 * 6) as dec:
        assert _Pair(dec.first.geometry, dec.second.geometry).ballot_mode2 is True
        ref13 = torch.zeros_like(experts.w1_blockscale)
        ref2 = torch.zeros_like(experts.w2_blockscale)
        dec.decode_all(ref13, ref2)
        torch.cuda.synchronize()

        out13 = torch.empty_like(ref13)
        out2 = torch.empty_like(ref2)
        bar0 = torch.empty(64, dtype=torch.int32, device=device)
        bar1 = torch.empty(64, dtype=torch.int32, device=device)

        # Capture and replay both sparse 2D ballot (rc=96 -> gy=24 -> min_gy=32)
        # and dense 1D bypass (rc=288 -> gy=96).
        for tokens, acts in ((16, (0, 1, 11, 37, 64, 96, 0)), (48, (0, 11, 96))):
            ids = torch.full((tokens, 6), -1, dtype=torch.int32, device=device)
            dec.decode(ids, out13, out2, barriers=(bar0, bar1))
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    dec.decode(ids, out13, out2, barriers=(bar0, bar1))
                torch.cuda.synchronize()

                for act in acts:
                    ids.fill_(-1)
                    if act > 0:
                        exps = torch.randperm(E, device=device)[:act].to(torch.int32)
                        ids.view(-1)[:act] = exps
                    else:
                        exps = torch.empty(0, dtype=torch.int32, device=device)
                    out13.view(torch.uint8).fill_(0x33)
                    out2.view(torch.uint8).fill_(0x44)
                    bar0.fill_(5)
                    bar1.fill_(9)

                    g.replay()
                    torch.cuda.synchronize()

                    assert torch.all(bar0 == 0) and torch.all(bar1 == 0)
                    for e in exps.tolist():
                        assert torch.equal(
                            out13.view(torch.uint8)[e], ref13.view(torch.uint8)[e]
                        )
                        assert torch.equal(
                            out2.view(torch.uint8)[e], ref2.view(torch.uint8)[e]
                        )
            finally:
                torch.cuda.synchronize()
                g.reset()


def test_mode2_ballot_cubin_abi_and_zero_local_spills():
    import cutlass
    import cutlass.cute as cute
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    require_b12x()
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not shutil.which(cuobjdump):
        pytest.skip("cuobjdump unavailable")
    plane = (
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int64, 8, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with tempfile.TemporaryDirectory() as dump_dir:
        for E in (32, 96, 384):
            for gpt in (8, 16, 32):
                g1 = (4608, 160, 1, 9, 2304, 160, E, gpt, 1, 3, 2)
                g2 = (5120, 72, 1, 9, 5120, 72, E, gpt, 1, 3, 1)
                pair = _Pair(g1, g2, False, False, None, False)
                assert pair.ballot_mode2 is (gpt <= 16)
                compiled = cute.compile(
                    pair,
                    *plane,
                    *plane,
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    0,
                    1,
                    1,
                    1,
                    1,
                    0,
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    0,
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    0,
                    1,
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
                    0,
                    0,
                    current_cuda_stream(),
                    options=f"--keep-cubin --dump-dir {dump_dir}",
                )
                with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
                    f.write(compiled.artifacts.CUBIN)
                    f.flush()
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", f.name], text=True
                    )
                    elf = subprocess.check_output(
                        [cuobjdump, "--dump-elf", f.name], text=True
                    )
                    assert "LOCAL:0" in res, res
                    assert "STACK:0" in res, res
                    n_params = elf.count("EIATTR_KPARAM_INFO")
                    assert n_params == 21, f"Expected 21 kernel params, got {n_params}"
