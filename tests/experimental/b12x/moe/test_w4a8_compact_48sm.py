"""48-SM compact W4A8 tuning ladder, wave-tail split-K, and microarchitecture tests."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from b12x._lib.compiler import clear_compile_cache
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a8_compact_activation import (
    W4A8CompactMicroActivationKernel,
)
from b12x.moe._shared.kernels.w4a8_compact_micro import (
    _DirectW4A8CompactLaunch,
    _compiled_direct_w4a8_compact,
    _split_k_buffer_sizes,
    compact_micro_fc1_min_blocks,
    launch_w4a8_compact_micro,
    micro_scratch_nbytes,
)
from b12x.moe._shared.kernels.w4a8_compact_projection import (
    W4A8CompactCoalescedFC1Kernel,
)
from b12x.moe.fused_moe._tuning import TUNING, validate_moe_decode_config
from b12x.preparation import DeviceIdentity
from tests.experimental.b12x.conftest import require_b12x
from tests.experimental.b12x.moe.test_compact_w4a8_backend_race import GB10, RTX, _query
from tests.experimental.b12x.moe.test_w4a8_compact_coalesced import _make_experts

RTX2000 = DeviceIdentity("nvidia", (12, 0), 34, "RTX PRO 2000 Blackwell")
SM121_64 = DeviceIdentity("nvidia", (12, 1), 64, "SM121 64-SM")
B300 = DeviceIdentity("nvidia", (10, 3), 160, "B300")


def _extract_em_cuda_cubins(path: Path) -> list[bytes]:
    data = path.read_bytes()
    cubins: list[bytes] = []
    pos = 1
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 64 <= len(data) and struct.unpack_from("<H", data, idx + 18)[0] == 190:
            e_phoff, e_shoff = struct.unpack_from("<QQ", data, idx + 32)
            e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(
                "<HHHH", data, idx + 54
            )
            size = 64
            if e_shoff and e_shnum:
                size = max(size, e_shoff + e_shentsize * e_shnum)
                for s in range(e_shnum):
                    off = idx + e_shoff + s * e_shentsize
                    if off + 40 <= len(data):
                        sh_type = struct.unpack_from("<I", data, off + 4)[0]
                        sh_off, sh_sz = struct.unpack_from("<QQ", data, off + 24)
                        if sh_type != 8:
                            size = max(size, sh_off + sh_sz)
            if e_phoff and e_phnum:
                size = max(size, e_phoff + e_phentsize * e_phnum)
                for p in range(e_phnum):
                    off = idx + e_phoff + p * e_phentsize
                    if off + 40 <= len(data):
                        p_off, _, _, p_filesz = struct.unpack_from(
                            "<QQQQ", data, off + 8
                        )
                        size = max(size, p_off + p_filesz)
            end = min(len(data), idx + size)
            cubins.append(data[idx:end])
            pos = end
    return cubins


def test_48sm_compact_grid_ladder_and_sm121_defaults():
    """Small-SM M<=8 compact micro exposes SM-exact physical grids while preserving tile_n=128 and M>=12 mac=16."""
    assert TUNING.candidate_contract_version >= 91

    for prequant in (False, True):
        for tokens in (1, 2, 4, 6, 8):
            q = _query(tokens, effort="default", prequantized_input=prequant)
            cfg = TUNING.default_config(q, GB10)
            assert cfg.backend == "micro"
            assert cfg.micro_fc1_tile_n == 64
            assert cfg.micro_fc1_pipeline_stages == 2
            assert cfg.compact_fuse_input_quantization is False
            assert cfg.max_active_clusters == (48 if tokens == 1 else 24)
            validate_moe_decode_config(q, cfg, GB10)

            plan = TUNING.eligible_plan(q, GB10)
            micro_cfgs = [c for _, c in plan.candidates if c.backend == "micro"]
            assert micro_cfgs
            assert cfg in micro_cfgs
            assert {c.micro_fc1_tile_n for c in micro_cfgs} == {64, 128}
            assert {c.micro_fc1_pipeline_stages for c in micro_cfgs} == {1, 2}
            for c in micro_cfgs:
                assert c.max_active_clusters is not None
                min_blocks = compact_micro_fc1_min_blocks(
                    tokens,
                    q.top_k,
                    c.micro_fc1_tile_n,
                    c.micro_fc1_pipeline_stages,
                    k=q.hidden_size,
                    fc1_split_k=True,
                    sm_count=GB10.sm_count,
                    coalesced=c.micro_fc1_coalesced,
                )
                assert (c.max_active_clusters * min_blocks) % GB10.sm_count == 0
                assert c.max_active_clusters not in {16, 32, 42}
            n64_macs = {
                c.max_active_clusters for c in micro_cfgs if c.micro_fc1_tile_n == 64
            }
            assert n64_macs == {12, 24, 36, 48}

            # effort="audit" lifts compact_small_sm_grid_exact and allows non-multiple caps.
            audit_q = _query(tokens, effort="audit", prequantized_input=prequant)
            audit_plan = TUNING.eligible_plan(audit_q, GB10)
            audit_micro = [c for _, c in audit_plan.candidates if c.backend == "micro"]
            assert {16, 32, 42, None} <= {c.max_active_clusters for c in audit_micro}
            mac16_cfg = replace(cfg, max_active_clusters=16)
            assert (
                TUNING.lower(audit_q, GB10, TUNING.config_payload(mac16_cfg))
                == mac16_cfg
            )

    # For M >= 12 on GB10, preserve the measured mac=16 (M=12..48) and mac=24 (M=64) defaults.
    for tokens, expected_mac in ((12, 16), (16, 16), (32, 16), (48, 16), (64, 24)):
        q = _query(tokens, effort="default")
        cfg = TUNING.default_config(q, GB10)
        assert cfg.backend == "micro"
        assert cfg.micro_fc1_tile_n == 64
        assert cfg.max_active_clusters == expected_mac
        plan = TUNING.eligible_plan(q, GB10)
        micro_cfgs = [c for _, c in plan.candidates if c.backend == "micro"]
        assert cfg in micro_cfgs
        assert expected_mac in {c.max_active_clusters for c in micro_cfgs}

    # Dynamic backend retains all small-SM ladder rungs (including 16 and 32 on 48 SMs
    # for materialized_fc1_cta_budget == 3, and all 10 capped rungs on 34 SMs).
    dyn_48 = [
        c
        for _, c in TUNING.eligible_plan(_query(24, effort="audit"), GB10).candidates
        if c.backend == "dynamic"
    ]
    assert {16, 32} <= {c.max_active_clusters for c in dyn_48}
    dyn_34 = [
        c
        for _, c in TUNING.eligible_plan(_query(24, effort="audit"), RTX2000).candidates
        if c.backend == "dynamic"
    ]
    assert {1, 2, 4, 8, 16, 17, 25, 29, 32, 34} <= {
        c.max_active_clusters for c in dyn_34
    }

    # Coalescing boundary edge cases in compact_micro_fc1_min_blocks / grid predicate:
    # 1) sm_count == 64, M == 1, K == 5120, tile_n == 128, stages == 1 is coalesced
    #    (min_blocks == 4), so mac in {16, 32, 48, 64} produce exact 64-SM grids.
    assert (
        compact_micro_fc1_min_blocks(
            1, 6, 128, 1, k=5120, fc1_split_k=True, sm_count=64
        )
        == 4
    )
    default_64_m1 = [
        c
        for _, c in TUNING.eligible_plan(
            _query(1, effort="default"), SM121_64
        ).candidates
        if c.backend == "micro"
        and c.micro_fc1_tile_n == 128
        and c.micro_fc1_pipeline_stages == 1
    ]
    assert {c.max_active_clusters for c in default_64_m1} == {16, 32, 48, 64}
    # 2) M == 1024, top_k == 6, tile_n == 128, stages == 1 is non-coalesced (min_blocks == 2).
    assert (
        compact_micro_fc1_min_blocks(
            1024, 6, 128, 1, k=5120, fc1_split_k=True, sm_count=48
        )
        == 2
    )
    assert (
        compact_micro_fc1_min_blocks(
            1024, 6, 128, 1, k=5120, fc1_split_k=True, sm_count=64
        )
        == 2
    )

    # 34-SM SM120 GPU keeps its uncapped default valid and retains wave-aligned
    # SM-relative M<=8 micro grids ({17, 25, 34}).
    q8 = _query(8, effort="default")
    cfg_2000 = TUNING.default_config(q8, RTX2000)
    plan_2000 = TUNING.eligible_plan(q8, RTX2000)
    micro_2000 = [c for _, c in plan_2000.candidates if c.backend == "micro"]
    assert cfg_2000 in micro_2000
    capped_2000 = {
        c.max_active_clusters for c in micro_2000 if c.max_active_clusters is not None
    }
    assert capped_2000 == {17, 25, 34}

    # Large-SM SM120 (188 SMs) and SM103 (160 SMs) remain untouched.
    for dev in (RTX, B300):
        q8_dev = _query(8, effort="default")
        cfg_dev = TUNING.default_config(q8_dev, dev)
        assert cfg_dev.max_active_clusters is None
        assert cfg_dev.micro_fc1_tile_n == 128
        plan_dev = TUNING.eligible_plan(q8_dev, dev)
        micro_dev = [c for _, c in plan_dev.candidates if c.backend == "micro"]
        assert None in {c.max_active_clusters for c in micro_dev}
        assert {64, 128} <= {c.micro_fc1_tile_n for c in micro_dev}


def test_wave_tail_split_k_smem_and_immutable_csf_contracts():
    """Verify wave-tail split-K bounds, split-depth ring 4-CTA SMEM fit, and coherent=False CSF."""
    for sm_count, expect_wave_tail in (
        (34, True),
        (48, True),
        (64, True),
        (84, False),
        (160, False),
        (188, False),
    ):
        launch = _DirectW4A8CompactLaunch(
            max_tokens=8,
            num_topk=6,
            k=5120,
            n=576,
            experts=384,
            input_scale_count=384,
            down_scale_count=384,
            swiglu_limit=10.0,
            fast_math=True,
            fc1_tile_n=64,
            csf_inline_scales=True,
            fc1_max_copy_groups=2,
            fuse_input_quantization=False,
            fc1_pipeline_stages=2,
            coalesced=True,
            use_pdl=True,
            fc1_split_k=True,
            sm_count=sm_count,
        )
        max_group_rows, partials_bytes, max_base_tasks = _split_k_buffer_sizes(
            8, 6, 576
        )
        assert launch.projection.split_k_wave_tail is expect_wave_tail
        assert launch.projection.split_k_max_base_tasks <= max_base_tasks
        assert (
            launch.projection.split_k_max_base_tasks * 2
            <= launch.projection.max_split_slots
        )
        assert (
            launch.coalesce.max_split_base_tasks
            == launch.projection.split_k_max_base_tasks
        )
        assert (
            launch.projection.max_split_slots * max_group_rows * 2 * 64 * 4
            <= partials_bytes
        )
        # Split-depth ring keeps 4 CTAs/SM inside 99 KiB SM121 SMEM (25344 B/CTA).
        assert launch.projection.split_depth_ring is True
        assert launch.projection.total_smem_bytes <= 25344
        assert launch.phase2.region_words * 4 <= 25344
        # Immutable CSF weight scale planes use non-coherent ld.global.nc even with use_pdl=True.
        assert launch.projection.csf_reader.coherent is False
        assert launch.phase2.csf_reader.coherent is False

    # Uncoalesced M=1 projection uses 4 CTAs/SM for 2-warp tile_n=64 and 2 CTAs/SM for tile_n=128.
    for tile_n, expected_mb in ((64, 4), (128, 2)):
        m1_launch = _DirectW4A8CompactLaunch(
            max_tokens=1,
            num_topk=6,
            k=5120,
            n=576,
            experts=384,
            input_scale_count=384,
            down_scale_count=384,
            swiglu_limit=10.0,
            fast_math=True,
            fc1_tile_n=tile_n,
            csf_inline_scales=True,
            coalesced=False,
            sm_count=48,
        )
        assert m1_launch.projection.min_blocks_per_mp == expected_mb

    # Explicit split_k_max_base_tasks > default_max_base is preserved when
    # split_k_wave_tail=False and clamped to default_max_base when True.
    act = W4A8CompactMicroActivationKernel(576, 384, swiglu_limit=10.0, fast_math=True)
    fc1_no_wt = W4A8CompactCoalescedFC1Kernel(
        5120,
        576,
        6,
        48,
        act,
        tile_n=64,
        max_group_rows=8,
        max_split_slots=512,
        max_split_base_tasks=200,
        split_k_target_tasks=192,
        split_k_max_base_tasks=120,
        split_k_wave_tail=False,
        sm_count=48,
    )
    assert fc1_no_wt.split_k_undergrid_max_base_tasks == 120
    fc1_wt = W4A8CompactCoalescedFC1Kernel(
        5120,
        576,
        6,
        48,
        act,
        tile_n=64,
        max_group_rows=8,
        max_split_slots=512,
        max_split_base_tasks=200,
        split_k_target_tasks=192,
        split_k_max_base_tasks=120,
        split_k_wave_tail=True,
        sm_count=48,
    )
    assert fc1_wt.split_k_undergrid_max_base_tasks == 48


def _make_exact_ng_ids(
    m: int, top_k: int, ng: int, device: torch.device
) -> torch.Tensor:
    pairs = m * top_k
    assert ng <= pairs
    return (
        torch.tensor([i % ng for i in range(pairs)], dtype=torch.int32, device=device)
        .view(m, top_k)
        .contiguous()
    )


@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("tile_n", [64, 128])
@pytest.mark.parametrize("max_copy_groups", [2, 1])
def test_w4a8_compact_wave_tail_splitk_and_inplace_mma_parity(
    csf_inline: bool,
    tile_n: int,
    max_copy_groups: int,
):
    """Verify 0-ULP parity (sk=0 vs uncoalesced) and wave-tail split_k=2 accuracy across odd ng."""
    device = require_b12x()
    e, k, n, top_k = 64, 5120, 576, 6
    experts, *_ = _make_experts(
        device,
        num_experts=e,
        hidden_size=k,
        intermediate_size=n,
        csf=csf_inline,
        seed=3031,
    )
    impl = experts._impl
    rep = impl.representation.value
    w13_scales = impl.nvfp4_csf.first.scales.storage if csf_inline else rep.w13_sfb
    w2_scales = impl.nvfp4_csf.second.scales.storage if csf_inline else rep.w2_sfb

    for m, ng in ((2, 6), (4, 13), (6, 16), (8, 22), (12, 48)):
        gen = torch.Generator(device="cpu").manual_seed(400 + m * 31 + ng)
        a = (torch.randn((m, k), generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        ids = _make_exact_ng_ids(m, top_k, ng, device)
        weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
            device=device, dtype=torch.float32
        )
        scratch = torch.empty(
            micro_scratch_nbytes(m, k, n, top_k), dtype=torch.uint8, device=device
        )
        out_uncoal = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        out_sk0 = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        out_sk1_a = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        out_sk1_b = torch.empty((m, k), dtype=torch.bfloat16, device=device)

        common = dict(
            scratch=scratch,
            a=a,
            topk_ids=ids,
            topk_weights=weights,
            w13=rep.w13_rp,
            w13_scales=w13_scales,
            w2=rep.w2_rp,
            w2_scales=w2_scales,
            alpha1=impl.w1_alphas,
            alpha2=impl.w2_alphas,
            input_scale=impl.a1_gscale,
            down_scale=impl.a2_gscale,
            max_tokens=m,
            num_topk=top_k,
            swiglu_limit=10.0,
            fast_math=True,
            csf_inline_scales=csf_inline,
            fc1_tile_n=tile_n,
            fc1_max_copy_groups=max_copy_groups,
            max_active_clusters=17 if tile_n == 64 else 34,
        )
        launch_w4a8_compact_micro(**common, output=out_uncoal, coalesced=False)
        launch_w4a8_compact_micro(
            **common, output=out_sk0, coalesced=True, use_pdl=True, fc1_split_k=False
        )
        scratch.fill_(0xA5)
        launch_w4a8_compact_micro(
            **common, output=out_sk1_a, coalesced=True, use_pdl=True, fc1_split_k=True
        )
        scratch.fill_(0x5A)
        launch_w4a8_compact_micro(
            **common, output=out_sk1_b, coalesced=True, use_pdl=True, fc1_split_k=True
        )
        torch.cuda.synchronize()

        # In-place MMA + FC1 split-depth ring remain 0-ULP bit-exact.
        assert torch.equal(out_sk0.view(torch.uint16), out_uncoal.view(torch.uint16))
        # Wave-tail split-K is strictly deterministic under poisoned scratch.
        assert torch.equal(out_sk1_a.view(torch.uint16), out_sk1_b.view(torch.uint16))
        # When sm_count <= base_tasks < gdimx or base_tasks >= 4 * gdimx, wave-tail
        # split_k stays at 1 (bit-exact 0-ULP vs sk=0).
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        base_tasks = ng * ((n + tile_n - 1) // tile_n)
        gdimx = (17 if tile_n == 64 else 34) * (4 if tile_n == 64 else 2)
        if sm_count <= 64 and (
            sm_count <= base_tasks < gdimx or base_tasks >= 4 * gdimx
        ):
            assert torch.equal(out_sk1_a.view(torch.uint16), out_sk0.view(torch.uint16))
        assert torch.isfinite(out_sk1_a).all()
        cos = torch.nn.functional.cosine_similarity(
            out_sk1_a.float().reshape(-1), out_sk0.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.9999, f"M={m} ng={ng} tile_n={tile_n} cos={cos}"
        max_diff = (out_sk1_a.float() - out_sk0.float()).abs().max().item()
        rms = out_sk0.float().pow(2).mean().sqrt().item()
        assert max_diff <= max(2e-2, 0.05 * rms), f"max_diff={max_diff} rms={rms}"


def test_w4a8_compact_48sm_cuda_graph_wave_tail_and_zero_task_pdl():
    """Captured CUDA graph switches across wave-tail split_k=2, split_k=1, and 0-task CTAs cleanly."""
    device = require_b12x()
    e, k, n, m, top_k = 64, 5120, 576, 8, 6
    experts, *_ = _make_experts(
        device, num_experts=e, hidden_size=k, intermediate_size=n, csf=True, seed=4041
    )
    impl = experts._impl
    rep = impl.representation.value
    w13_csf = impl.nvfp4_csf.first.scales.storage
    w2_csf = impl.nvfp4_csf.second.scales.storage

    gen = torch.Generator(device="cpu").manual_seed(4042)
    a = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = _make_exact_ng_ids(m, top_k, 16, device)
    weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    scratch = torch.full(
        (micro_scratch_nbytes(m, k, n, top_k),), 0xA5, dtype=torch.uint8, device=device
    )
    out_got = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=w13_csf,
        w2=rep.w2_rp,
        w2_scales=w2_csf,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=m,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        csf_inline_scales=True,
        fc1_tile_n=64,
        coalesced=True,
        use_pdl=True,
        max_active_clusters=17,
    )
    launch_w4a8_compact_micro(**common, output=out_got, fc1_split_k=True)
    launch_w4a8_compact_micro(**common, output=out_ref, fc1_split_k=False)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_w4a8_compact_micro(**common, output=out_got, fc1_split_k=True)

    patterns = [
        _make_exact_ng_ids(m, top_k, 6, device),
        _make_exact_ng_ids(m, top_k, 13, device),
        _make_exact_ng_ids(m, top_k, 16, device),
        _make_exact_ng_ids(m, top_k, 22, device),
        torch.full((m, top_k), -1, dtype=torch.int32, device=device),
        _make_exact_ng_ids(m, top_k, 11, device),
    ]
    try:
        with kernel_resolution_guard("48sm wave-tail replay"):
            for idx, pat in enumerate(patterns):
                ids.copy_(pat)
                out_got.fill_(float("nan"))
                alloc_before = torch.cuda.memory_stats(device)[
                    "allocation.all.allocated"
                ]
                graph.replay()
                torch.cuda.synchronize()
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == alloc_before
                )
                snap = out_got.clone()
                for _ in range(8):
                    graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_got.view(torch.uint16), snap.view(torch.uint16))
                if idx == 4:
                    assert torch.all(out_got == 0)
                else:
                    launch_w4a8_compact_micro(
                        **common, output=out_ref, fc1_split_k=False
                    )
                    torch.cuda.synchronize()
                    cos = torch.nn.functional.cosine_similarity(
                        out_got.float().reshape(-1), out_ref.float().reshape(-1), dim=0
                    ).item()
                    assert cos > 0.9999, f"pattern {idx} cos={cos}"
    finally:
        graph.reset()


def test_w4a8_compact_sass_inplace_mma_csf_nc_and_pdl_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify compiled SASS emits in-place QMMA, immutable CSF LDG.E.CONSTANT, and PDL ACQBULK ordering."""
    device = require_b12x()
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump"
        if Path("/usr/local/cuda/bin/cuobjdump").exists()
        else None
    )
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    cache_dir = tmp_path / "compact_sass"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    _compiled_direct_w4a8_compact.cache_clear()
    try:
        _compiled_direct_w4a8_compact(
            int(device.index or 0),
            8,
            6,
            5120,
            576,
            384,
            torch.int32,
            384,
            384,
            10.0,
            True,
            fc1_tile_n=64,
            csf_inline_scales=True,
            fc1_max_copy_groups=2,
            fuse_input_quantization=False,
            fc1_pipeline_stages=2,
            coalesced=True,
            use_pdl=True,
            fc1_split_k=True,
            sm_count=48,
        )
    finally:
        clear_compile_cache()
        _compiled_direct_w4a8_compact.cache_clear()

    objs = sorted(cache_dir.rglob("*.o"))
    assert objs
    found_fc1 = False
    found_fc2 = False
    for obj in objs:
        for cubin in _extract_em_cuda_cubins(obj):
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                res = subprocess.check_output(
                    [cuobjdump, "-res-usage", tf.name], text=True
                )
                sass = subprocess.check_output([cuobjdump, "-sass", tf.name], text=True)
            res_map: dict[str, str] = {}
            cur_fn = None
            for line in res.splitlines():
                m_fn = re.search(r"Function\s+(\S+):", line)
                if m_fn:
                    cur_fn = m_fn.group(1)
                elif cur_fn and "REG:" in line:
                    res_map[cur_fn] = line.strip()
            for block in re.split(r"(?=Function\s*:\s*)", sass):
                m_fn = re.search(r"Function\s*:\s*(\S+)", block)
                if not m_fn:
                    continue
                fname = m_fn.group(1)
                lines = block.splitlines()
                if "CoalescedFC1" in fname:
                    found_fc1 = True
                    fn_res = res_map.get(fname, "")
                    m_reg = re.search(r"REG:(\d+)", fn_res)
                    assert m_reg and int(m_reg.group(1)) <= 128
                    assert "LOCAL:0" in fn_res
                    # Zero LDG/LDGSTS/STG before ACQBULK.
                    acq_seen = False
                    for line in lines:
                        if "ACQBULK" in line:
                            acq_seen = True
                            break
                        assert not re.search(r"\b(LDG|LDGSTS|STG)\b", line), line
                    assert acq_seen
                    assert any("PREEXIT" in l for l in lines)
                    # Immutable CSF scale loads emit LDG.E.*CONSTANT; dynamic loads remain coherent.
                    assert any(re.search(r"\bLDG\.E\b.*\bCONSTANT\b", l) for l in lines)
                    assert any(
                        re.search(r"\bLDG\.E\b", l) and "CONSTANT" not in l
                        for l in lines
                    )
                    # In-place accumulating QMMA (no RZ accumulator operand).
                    qmmas = [l for l in lines if "QMMA.SF.16832" in l]
                    assert len(qmmas) >= 8
                    assert all(", RZ," not in l for l in qmmas)
                elif "CoalescedFC2" in fname:
                    found_fc2 = True
                    assert "LOCAL:0" in res_map.get(fname, "")
                    assert any("ACQBULK" in l for l in lines)
                    assert any(re.search(r"\bLDG\.E\b.*\bCONSTANT\b", l) for l in lines)
    assert found_fc1 and found_fc2
