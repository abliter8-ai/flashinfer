"""Contract and GB10 CUDA checks for SM121 compressed sparse MLA swa32_pipe defaults."""

from __future__ import annotations

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import compressed_sparse_mla as mla
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_deepseek_v41_cache_reference,
)
from b12x.attention.compressed_sparse_mla._tuning import (
    TUNING,
    contract_for_query,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.device import detect_device

from tests.experimental.b12x.conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "B300")


def _make_query(
    *,
    mode: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    cache_format: str = "deepseek_v41",
    compute_mode: str = "auto",
    effort: AutotuneEffort = AutotuneEffort.DEFAULT,
    q_angles_present: bool = False,
    mxfp8_inv_rope_heads_per_group: int = 0,
    fused_mxfp8_wo: bool = False,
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
        mode=mode,
        compute_mode=compute_mode,
        fused_mxfp8_wo=fused_mxfp8_wo,
    )
    inv_kwargs = dict(
        q=q,
        swa_k_cache=swa,
        indexed_k_cache=idx,
        out=None
        if (fused_mxfp8_wo or mxfp8_inv_rope_heads_per_group > 0)
        else torch.empty_like(q),
        q_angles_present=q_angles_present,
        mxfp8_inv_rope_heads_per_group=mxfp8_inv_rope_heads_per_group,
    )
    if fused_mxfp8_wo:
        inv_kwargs.update(
            mxfp8_wo_out=SimpleNamespace(
                values=torch.empty(
                    (rows, 8 * 512, heads // 8), dtype=torch.float8_e4m3fn
                )
            ),
            positions=torch.zeros((rows,), dtype=torch.int32),
            cos_sin_cache=torch.zeros((16, 64), dtype=torch.float32),
            mxfp8_heads_per_group=8,
        )
    inv = mla.invocation_from_tensors(**inv_kwargs)
    plan = mla.plan(caps, invocation=inv)
    return replace(plan.query, autotune_effort=effort)


@pytest.mark.parametrize(
    (
        "mode",
        "cache_format",
        "compute_mode",
        "heads",
        "rows",
        "swa_width",
        "indexed_width",
        "expected",
    ),
    [
        # SWA width boundary: <256 stays False, >=256 enables swa32_pipe on SM121.
        ("extend", "deepseek_v41", "auto", 64, 16, 64, 0, False),
        ("extend", "deepseek_v41", "auto", 64, 16, 128, 2048, False),
        ("extend", "deepseek_v41", "auto", 64, 16, 255, 2048, False),
        ("extend", "deepseek_v41", "auto", 64, 16, 256, 0, True),
        ("extend", "deepseek_v41", "auto", 64, 16, 256, 2048, True),
        ("extend", "deepseek_v41", "auto", 64, 512, 512, 2048, True),
        ("extend", "deepseek_v41", "auto", 32, 128, 512, 2048, True),
        ("extend", "deepseek_v41", "auto", 96, 16, 512, 2048, True),
        ("extend", "deepseek_v41", "auto", 128, 512, 2048, 0, True),
        ("verify", "deepseek_v41", "auto", 64, 4, 512, 2048, True),
        ("draft_extend", "deepseek_v41", "auto", 64, 16, 512, 2048, True),
        # Explicit compute_mode="bf16" uses _ARITHMETIC_TUNING and still enables swa32_pipe.
        ("extend", "deepseek_v41", "bf16", 64, 16, 512, 2048, True),
        ("decode", "deepseek_v41", "bf16", 64, 16, 512, 2048, True),
        # Decode single-pass vs split-decode boundary on SM121.
        ("decode", "deepseek_v41", "auto", 64, 4, 512, 2048, False),
        ("decode", "deepseek_v41", "auto", 64, 8, 512, 2048, True),
        ("decode", "deepseek_v41", "auto", 64, 16, 512, 2048, True),
        ("decode", "deepseek_v41", "auto", 128, 2, 512, 2048, False),
        ("decode", "deepseek_v41", "auto", 128, 4, 512, 2048, True),
        ("decode", "deepseek_v41", "auto", 32, 8, 512, 2048, False),
        ("decode", "deepseek_v41", "auto", 32, 16, 512, 2048, True),
        ("decode", "deepseek_v41", "auto", 64, 8, 512, 0, False),
        ("decode", "deepseek_v41", "auto", 64, 16, 512, 0, True),
        ("decode", "deepseek_v41", "auto", 32, 16, 256, 0, True),
        ("decode", "deepseek_v41", "auto", 32, 16, 512, 0, True),
        # Decode single-pass with swa_width=128 stays False.
        ("decode", "deepseek_v41", "auto", 64, 16, 128, 2048, False),
        ("decode", "deepseek_v41", "auto", 128, 8, 128, 512, False),
        # Non-32-multiple heads stay False.
        ("extend", "deepseek_v41", "auto", 8, 16, 512, 2048, False),
        ("extend", "deepseek_v41", "auto", 16, 16, 512, 2048, False),
        ("extend", "deepseek_v41", "auto", 24, 16, 512, 2048, False),
        ("extend", "deepseek_v41", "auto", 48, 16, 512, 2048, False),
        ("decode", "deepseek_v41", "auto", 16, 32, 512, 2048, False),
        # DeepSeek-V4 always stays False.
        ("extend", "deepseek_v4", "auto", 64, 16, 512, 2048, False),
        ("decode", "deepseek_v4", "auto", 64, 16, 2048, 0, False),
    ],
)
def test_sm121_swa32_pipe_default_boundaries_and_arch_isolation(
    mode: str,
    cache_format: str,
    compute_mode: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    expected: bool,
) -> None:
    query = _make_query(
        mode=mode,
        heads=heads,
        rows=rows,
        swa_width=swa_width,
        indexed_width=indexed_width,
        cache_format=cache_format,
        compute_mode=compute_mode,
    )
    contract = contract_for_query(query)
    cfg_sm121 = contract.default_config(query, SM121)
    assert cfg_sm121.swa32_pipe is expected
    contract.validate_config(query, cfg_sm121, SM121)

    # SM120, SM103, and device=None defaults stay strictly False.
    for other in (SM120, SM103, None):
        cfg_other = contract.default_config(query, other)
        assert cfg_other.swa32_pipe is False
        contract.validate_config(query, cfg_other, other)


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {"q_angles_present": True},
        {"mxfp8_inv_rope_heads_per_group": 8},
        {"fused_mxfp8_wo": True},
    ],
)
def test_sm121_swa32_pipe_enabled_across_fused_query_contracts(
    extra_kwargs: dict[str, object],
) -> None:
    query = _make_query(
        mode="extend",
        heads=64,
        rows=64,
        swa_width=512,
        indexed_width=2048,
        **extra_kwargs,
    )
    contract = contract_for_query(query)
    cfg_sm121 = contract.default_config(query, SM121)
    assert cfg_sm121.swa32_pipe is True
    contract.validate_config(query, cfg_sm121, SM121)

    for other in (SM120, SM103, None):
        assert contract.default_config(query, other).swa32_pipe is False


def test_sm121_swa32_pipe_preserves_parameter_space_and_contract_versions() -> None:
    # Schema versions remain stable; candidate_contract_version bumped for SM120 single_pass racing.
    assert TUNING.query_schema_version == 29
    assert TUNING.config_schema_version == 24
    assert TUNING.candidate_contract_version == 10

    # Fast ParameterSpace.validate sweep over a broad matrix of geometries.
    for mode in ("decode", "extend", "verify", "draft_extend"):
        for compute_mode in ("auto", "bf16"):
            for heads in (16, 24, 32, 64, 128):
                for rows in (1, 4, 8, 16, 64):
                    for swa_width, indexed_width in (
                        (64, 0),
                        (128, 512),
                        (256, 0),
                        (512, 0),
                        (512, 2048),
                    ):
                        q = _make_query(
                            mode=mode,
                            heads=heads,
                            rows=rows,
                            swa_width=swa_width,
                            indexed_width=indexed_width,
                            compute_mode=compute_mode,
                        )
                        contract = contract_for_query(q)
                        for dev in (SM121, SM120, SM103, None):
                            cfg = contract.default_config(q, dev)
                            space = contract.parameter_space(q, dev)
                            space.validate(FrozenMapping(asdict(cfg)))

    # Effort=OFF singleton, DEFAULT/AUDIT reachability, and zero candidate pruning.
    for mode, heads, rows, swa_width, indexed_width in (
        ("decode", 64, 16, 512, 2048),
        ("decode", 64, 16, 512, 0),
        ("decode", 64, 16, 128, 2048),
        ("extend", 64, 128, 512, 2048),
        ("verify", 128, 4, 256, 2048),
    ):
        for compute_mode in ("auto", "bf16"):
            q = _make_query(
                mode=mode,
                heads=heads,
                rows=rows,
                swa_width=swa_width,
                indexed_width=indexed_width,
                compute_mode=compute_mode,
            )
            contract = contract_for_query(q)
            default_cfg = contract.default_config(q, SM121)
            off_cfgs = {
                c
                for _, c in contract.choices(
                    replace(q, autotune_effort=AutotuneEffort.OFF), SM121
                )
            }
            def_cfgs = {
                c
                for _, c in contract.choices(
                    replace(q, autotune_effort=AutotuneEffort.DEFAULT), SM121
                )
            }
            audit_cfgs = {
                c
                for _, c in contract.choices(
                    replace(q, autotune_effort=AutotuneEffort.AUDIT), SM121
                )
            }
            assert off_cfgs == {default_cfg}
            assert default_cfg in def_cfgs
            assert def_cfgs <= audit_cfgs
            # Both swa32_pipe=False and swa32_pipe=True remain reachable in DEFAULT and AUDIT.
            bf16_sp_pipes = {
                c.swa32_pipe
                for c in def_cfgs
                if c.single_pass and c.v41_compute_mode == "bf16"
            }
            assert bf16_sp_pipes == {False, True}
            # Explicit override pinning swa32_pipe=False on SM121 remains accepted.
            pinned_off = replace(default_cfg, swa32_pipe=False)
            assert (
                contract.configure(q, device=SM121, override=pinned_off).pinned
                == pinned_off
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

    session.prepare((plan.request(name="sm121-swa32-pipe", prepare_call=prepare_call),))
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
    return mla.bind(plan, scratch=scratch, **bind_args), scratch


@pytest.mark.parametrize(
    (
        "mode",
        "heads",
        "rows",
        "swa_width",
        "indexed_width",
        "use_sink",
        "return_lse",
        "compute_mode",
        "expect_swa32_pipe",
    ),
    [
        ("decode", 64, 16, 512, 2048, True, True, "auto", True),
        ("decode", 64, 16, 512, 0, False, False, "auto", True),
        ("verify", 128, 4, 512, 2048, False, True, "bf16", True),
        ("extend", 32, 16, 256, 512, True, True, "auto", True),
        # Boundary control: swa_width=128 stays on swa32_pipe=False by default.
        ("decode", 64, 16, 128, 512, False, False, "auto", False),
    ],
)
@torch.inference_mode()
def test_sm121_swa32_pipe_default_parity_and_cudagraph(
    mode: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    use_sink: bool,
    return_lse: bool,
    compute_mode: str,
    expect_swa32_pipe: bool,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 swa32_pipe default test requires SM121 GPU")

    page_size = 64
    has_idx = indexed_width > 0
    num_swa_pages = max(4, swa_width // page_size + 2)
    num_idx_pages = max(4, indexed_width // page_size + 2) if has_idx else 0
    gen = torch.Generator(device=device).manual_seed(
        20261213 + heads + rows + swa_width
    )

    gs = torch.linspace(0.05, 0.5, 32, device=device).repeat_interleave(16)
    swa_kv = (
        torch.randn((num_swa_pages * page_size, 512), device=device, generator=gen) * gs
    ).bfloat16()
    swa_packed = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    swa_cache = torch.zeros(
        (num_swa_pages + 1, swa_packed.shape[1]), device=device, dtype=torch.uint8
    )
    swa_cache[1:].copy_(swa_packed)

    if has_idx:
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
        idx_cache = None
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
    # Inject partial-validity (-1) holes and an all-invalid 32-row sub-tile on a full row.
    if rows >= 4 and swa_width >= 256:
        swa_indices[rows - 1, 10:15] = -1
        swa_indices[rows - 1, 64:96] = -1
    # Cover zero-length row and sub-32 / 32-boundary / 64-boundary SWA lengths.
    pattern = [0, 1, 31, 32, 33, 64, 65, swa_width]
    swa_lengths = torch.tensor(
        [
            min(pattern[i], swa_width) if i < len(pattern) else swa_width
            for i in range(rows)
        ],
        dtype=torch.int32,
        device=device,
    )
    if has_idx:
        idx_indices = (
            torch.arange(indexed_width, device=device, dtype=torch.int32)
            .repeat(rows, 1)
            .contiguous()
        )
        idx_lengths = torch.full(
            (rows,), indexed_width, dtype=torch.int32, device=device
        )
        idx_lengths[0] = 0
        idx_lengths[1] = 65
    else:
        idx_indices = None
        idx_lengths = None

    attn_sink = (
        torch.linspace(-1.0, 0.5, heads, device=device, dtype=torch.float32)
        if use_sink
        else None
    )

    out_default = torch.full_like(q, float("nan"))
    out_graph = torch.full_like(q, float("nan"))
    caps = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        swa_page_size=page_size,
        indexed_page_size=page_size if has_idx else None,
        max_page_table_width=num_idx_pages if has_idx else 0,
        cache_format="deepseek_v41",
        mode=mode,
        use_cuda_graph=True,
        compute_mode=compute_mode,
    )
    inv = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=attn_sink,
        out=out_default,
        return_lse=return_lse,
    )
    plan = mla.plan(caps, invocation=inv)
    bind_args = dict(q=q, swa_indices=swa_indices, swa_lengths=swa_lengths)
    if has_idx:
        bind_args.update(
            indexed_indices=idx_indices,
            indexed_lengths=idx_lengths,
            indexed_page_table=page_table,
        )
    run_args = dict(
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        sm_scale=512**-0.5,
        attn_sink=attn_sink,
        return_lse=return_lse,
    )

    with PreparationSession(device=device, autotune=False, cache_dir=None) as session:
        binding, _scratch = _prepare_and_bind(
            session, plan, bind_args, run_args, out_default
        )
        assert plan.selection.config.single_pass is True
        assert plan.selection.config.v41_compute_mode == "bf16"
        assert plan.selection.config.swa32_pipe is expect_swa32_pipe

        res_def = mla.run(binding=binding, **run_args, out=out_default)
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        assert torch.equal(out_default[0], torch.zeros_like(out_default[0]))
        lse_def = res_def[1].clone() if return_lse else None

        # Compare unmocked default against explicit swa32_pipe=False override.
        if expect_swa32_pipe:
            ref_cfg = replace(plan.selection.config, swa32_pipe=False)
            out_off = torch.full_like(q, float("nan"))
            ref_plan = mla.plan(caps, invocation=inv, override=ref_cfg)
            ref_binding, _ref_scratch = _prepare_and_bind(
                session, ref_plan, bind_args, run_args, out_off
            )
            assert ref_plan.selection.config.swa32_pipe is False
            res_off = mla.run(binding=ref_binding, **run_args, out=out_off)
            torch.cuda.synchronize()
            assert torch.isfinite(out_off).all()
            assert (out_default.float() - out_off.float()).abs().max().item() < 2e-3
            if return_lse:
                lse_off = res_off[1]
                assert torch.equal(torch.isinf(lse_def), torch.isinf(lse_off))
                finite = torch.isfinite(lse_def)
                torch.testing.assert_close(
                    lse_def[finite], lse_off[finite], atol=1e-4, rtol=1e-4
                )

        # Independent FP32 reference parity (compacting -1 holes for the reference).
        ref_swa_idx = torch.full_like(swa_indices, -1)
        ref_swa_len = torch.zeros_like(swa_lengths)
        for r in range(rows):
            lim = min(int(swa_lengths[r].item()), swa_width)
            valid_r = swa_indices[r, :lim]
            valid_r = valid_r[valid_r >= 0]
            ref_swa_len[r] = int(valid_r.numel())
            if valid_r.numel() > 0:
                ref_swa_idx[r, : valid_r.numel()] = valid_r
        ref_out = compressed_sparse_mla_reference(
            q=q,
            swa_k_cache=swa_cache,
            swa_indices=ref_swa_idx,
            swa_topk_lengths=ref_swa_len,
            sm_scale=512**-0.5,
            swa_page_size=page_size,
            extra_k_cache=idx_cache,
            extra_indices=(idx_indices + page_size) if has_idx else None,
            extra_topk_lengths=idx_lengths,
            extra_page_size=page_size if has_idx else None,
            attn_sink=attn_sink,
            cache_format="deepseek_v41",
        )
        assert (out_default.float() - ref_out.float()).abs().max().item() < 5e-2

        # Bitwise CUDAGraph replay with live-mutated q and sequence lengths.
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                mla.run(binding=binding, **run_args, out=out_graph)
            q.mul_(0.85)
            swa_lengths[2] = 0
            if has_idx:
                idx_lengths[2] = 0
            g.replay()
            mla.run(binding=binding, **run_args, out=out_default)
            torch.cuda.synchronize()
            assert torch.equal(out_graph, out_default)
            assert torch.equal(out_graph[2], torch.zeros_like(out_graph[2]))
        finally:
            g.reset()


@pytest.mark.parametrize("has_extra", [False, True])
@torch.inference_mode()
def test_swa32_pipe_phase_wrap_and_dual_cache_handoff_stress(has_extra: bool) -> None:
    """Regression test for idle-IO-warp mbarrier phase-wrap deadlock under swa32_pipe.

    Exercises multi-wave grids (rows=256, heads=64 -> 512 CTAs) across SWA lengths
    spanning 0..8 32-row sub-tiles (including swa_sub_tiles == 4 where swa_empty_bar
    wraps 0 -> 1 -> 0) and, when has_extra=True, indexed tile counts 0..10 (covering
    the num_extra_tiles > 1 swa32->indexed barrier(1) handoff, phase=1 waits at
    num_extra_tiles >= 7, and 3-stage 0 -> 1 -> 0 wrap at num_extra_tiles == 10).
    """
    device = require_b12x()
    from b12x.attention._shared.mla.prefill_mg import run_unified_prefill_mg
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    rows, heads, page_size = 256, 64, 64
    swa_width = 256
    idx_width = 640 if has_extra else 0
    gen = torch.Generator(device=device).manual_seed(20261215 + int(has_extra))
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )

    gs = torch.linspace(0.05, 0.5, 32, device=device).repeat_interleave(16)
    swa_kv = (
        torch.randn((swa_width, 512), device=device, generator=gen) * gs
    ).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    swa_indices = (
        torch.arange(swa_width, device=device, dtype=torch.int32)
        .repeat(rows, 1)
        .contiguous()
    )
    # Cycle through 0..8 SWA32 sub-tiles, heavily weighting 128 (exact 0->1->0 wrap).
    # Length 11 is coprime to len(idx_len_pattern) == 8 so all (swa, idx) pairs execute.
    swa_len_pattern = [0, 1, 32, 64, 96, 128, 128, 160, 192, 224, 256]
    swa_lengths = torch.tensor(
        [swa_len_pattern[i % len(swa_len_pattern)] for i in range(rows)],
        dtype=torch.int32,
        device=device,
    )

    if has_extra:
        idx_kv = (
            torch.randn((idx_width, 512), device=device, generator=gen) * gs.flip(0)
        ).bfloat16()
        idx_cache = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=page_size, cache_kind="indexed"
        )
        idx_indices = (
            torch.arange(idx_width, device=device, dtype=torch.int32)
            .repeat(rows, 1)
            .contiguous()
        )
        # Spans 0..10 64-row Indexed tiles: hits handoff (>1), phase=1 wait (>=7),
        # and full 3-stage 0 -> 1 -> 0 phase wrap (10).
        idx_len_pattern = [0, 1, 64, 128, 256, 448, 512, 640]
        idx_lengths = torch.tensor(
            [idx_len_pattern[i % len(idx_len_pattern)] for i in range(rows)],
            dtype=torch.int32,
            device=device,
        )
    else:
        idx_cache = None
        idx_indices = None
        idx_lengths = None

    q = (
        torch.randn(
            (rows, heads, 512), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.15
    ).contiguous()
    sm_scale = 512**-0.5

    out_swa32 = torch.full_like(q, float("nan"))
    out_ref = torch.full_like(q, float("nan"))
    common_kwargs = dict(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        topk_length=swa_lengths,
        sm_scale=sm_scale,
        page_block_size=page_size,
        model_type=ModelType.DSV41,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=2,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size if has_extra else None,
        traits_override=traits,
    )

    run_unified_prefill_mg(**common_kwargs, output=out_ref, swa32_pipe=False)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_ref).all()
    out_ref_f32 = out_ref.float()

    worst_diff = torch.zeros((), device=device, dtype=torch.float32)
    all_finite = torch.ones((), device=device, dtype=torch.bool)
    row0_zero = torch.ones((), device=device, dtype=torch.bool)
    for _ in range(20):
        out_swa32.fill_(float("nan"))
        run_unified_prefill_mg(**common_kwargs, output=out_swa32, swa32_pipe=True)
        all_finite = all_finite & torch.isfinite(out_swa32).all()
        worst_diff = torch.maximum(
            worst_diff, (out_swa32.float() - out_ref_f32).abs().max()
        )
        row0_zero = row0_zero & (out_swa32[0] == 0).all()
    torch.cuda.synchronize(device)

    assert bool(all_finite.item())
    assert worst_diff.item() < 2e-3
    # Row 0 has swa_length=0 (and idx_length=0 when has_extra=True).
    assert bool(row0_zero.item())
