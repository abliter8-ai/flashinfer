"""Contract and GB10 CUDA checks for SM121 compressed sparse MLA single-pass decode."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import compressed_sparse_mla as mla
from b12x.attention._shared.mla.compressed_api import (
    _should_use_sm121_single_pass_decode,
)
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_compressed_sparse_mla_kv_cache_reference,
    pack_deepseek_v41_cache_reference,
)
from b12x.attention.compressed_sparse_mla._tuning import (
    SparseMlaConfig,
    TUNING,
    _single_pass,
    _decode_single_pass_supported,
    contract_for_query,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.device import detect_device

from tests.experimental.b12x.conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "B300")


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


@pytest.mark.parametrize(
    ("cache_format", "heads", "rows", "swa_width", "indexed_width", "expected"),
    [
        # DeepSeek-V4.1 dual-cache: row_heads >= 512 across all widths for single-partition heads.
        ("deepseek_v41", 64, 4, 128, 512, False),
        ("deepseek_v41", 64, 8, 128, 512, True),
        ("deepseek_v41", 64, 16, 128, 2048, True),
        ("deepseek_v41", 128, 2, 128, 512, False),
        ("deepseek_v41", 128, 4, 128, 512, True),
        ("deepseek_v41", 128, 8, 128, 2048, True),
        ("deepseek_v41", 32, 8, 128, 512, False),
        ("deepseek_v41", 32, 16, 128, 512, True),
        ("deepseek_v41", 32, 16, 128, 2048, True),
        ("deepseek_v41", 16, 16, 128, 512, False),
        ("deepseek_v41", 16, 32, 128, 512, True),
        ("deepseek_v41", 16, 32, 128, 2048, True),
        # Multi-partition head counts stay on split decode by default (reachable via autotuner).
        ("deepseek_v41", 24, 32, 128, 512, False),
        ("deepseek_v41", 48, 32, 128, 512, False),
        ("deepseek_v41", 8, 64, 128, 512, False),
        # Zero SWA width stays on split decode.
        ("deepseek_v41", 64, 32, 0, 2048, False),
        # SWA-only V4.1: row_heads >= 1024 (plus legacy H=32 R>=16 chunks<=10).
        ("deepseek_v41", 64, 8, 512, 0, False),
        ("deepseek_v41", 64, 16, 512, 0, True),
        ("deepseek_v41", 64, 16, 128, 0, True),
        ("deepseek_v41", 32, 16, 128, 0, True),
        # DeepSeek-V4 (584 B/tok FP8): row_heads >= 1024 (plus legacy H=32 R>=16 chunks<=10).
        ("deepseek_v4", 64, 8, 128, 2048, False),
        ("deepseek_v4", 64, 16, 128, 512, True),
        ("deepseek_v4", 64, 16, 128, 2048, True),
        ("deepseek_v4", 128, 8, 128, 2048, True),
        ("deepseek_v4", 32, 16, 128, 512, True),
        ("deepseek_v4", 32, 16, 128, 2048, False),
        ("deepseek_v4", 32, 32, 128, 2048, True),
        # Non-exact DSV4 SWA width stays on split decode to avoid runtime pad() allocation.
        ("deepseek_v4", 64, 32, 256, 512, False),
    ],
)
def test_sm121_single_pass_decode_heuristic_boundaries(
    cache_format: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    expected: bool,
) -> None:
    query = _decode_query(
        heads=heads,
        rows=rows,
        swa_width=swa_width,
        indexed_width=indexed_width,
        cache_format=cache_format,
    )
    assert _single_pass(query, SM121) is expected
    assert _single_pass(query, SM120) is False
    assert _single_pass(query, SM103) is False
    assert _single_pass(query, None) is False
    assert (
        _should_use_sm121_single_pass_decode(
            rows=rows,
            heads=heads,
            swa_width=swa_width,
            indexed_width=indexed_width,
            swa_page_size=64,
            indexed_page_size=64 if indexed_width > 0 else None,
            compute_capability=(12, 1),
            cache_format=cache_format,
        )
        is expected
    )

    cfg = TUNING.configure(query, device=SM121).default
    assert cfg.single_pass is expected
    if expected:
        assert (cfg.max_chunks_per_row, cfg.split_chunk_size) == (1, 1)
        assert cfg.v41_heads_per_block == 16


@pytest.mark.parametrize("cache_format", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize(
    "heads,rows", [(8, 64), (16, 32), (24, 32), (48, 16), (64, 4), (64, 16), (128, 8)]
)
def test_sm121_autotuner_races_both_single_pass_and_split_decode(
    cache_format: str, heads: int, rows: int
) -> None:
    query = _decode_query(
        heads=heads,
        rows=rows,
        swa_width=128,
        indexed_width=512,
        cache_format=cache_format,
    )
    assert _decode_single_pass_supported(query, SM121) is True
    assert _decode_single_pass_supported(query, SM120) is True
    assert _decode_single_pass_supported(query, SM103) is False
    assert _decode_single_pass_supported(query, None) is False

    contract = contract_for_query(query)
    previous = set()
    for effort in AutotuneEffort:
        q_eff = replace(query, autotune_effort=effort)
        configs = {cfg for _, cfg in contract.choices(q_eff, SM121)}
        default = contract.default_config(q_eff, SM121)
        assert default in configs
        assert previous <= configs
        for cfg in configs:
            contract.validate_config(q_eff, cfg, SM121)
        if effort is AutotuneEffort.OFF:
            assert configs == {default}
        else:
            assert {cfg.single_pass for cfg in configs} == {False, True}
        previous = configs

    # SM120 races single_pass in (False, True) while preserving split decode default.
    sm120_configs = {cfg for _, cfg in contract.choices(query, SM120)}
    assert {cfg.single_pass for cfg in sm120_configs} == {False, True}
    assert contract.default_config(query, SM120).single_pass is False
    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16" if cache_format == "deepseek_v41" else "fp8",
        v41_heads_per_block=16,
    )
    assert contract.configure(query, device=SM121, override=sp_cfg).pinned == sp_cfg
    assert contract.configure(query, device=SM120, override=sp_cfg).pinned == sp_cfg
    # Non-SM120+ devices (SM103) and device=None remain split-only and reject single_pass=True.
    sm103_configs = {cfg for _, cfg in contract.choices(query, SM103)}
    assert {cfg.single_pass for cfg in sm103_configs} == {False}
    with pytest.raises(ValueError, match="does not match the declared query"):
        contract.validate_config(query, sp_cfg, SM103)
    with pytest.raises(ValueError, match="does not match the declared query"):
        contract.validate_config(query, sp_cfg, None)

    # Pinning split decode on an SM121 single-pass default succeeds too.
    split_cfg = next(cfg for cfg in previous if not cfg.single_pass)
    assert (
        contract.configure(query, device=SM121, override=split_cfg).pinned == split_cfg
    )

    # Invalid single-pass geometry is still rejected.
    with pytest.raises(ValueError, match="no split workspace"):
        contract.validate_config(
            query, replace(sp_cfg, max_chunks_per_row=10, split_chunk_size=64), SM121
        )


@pytest.mark.parametrize("swa_width", [2051, 2112])
def test_dsv4_rejects_glm_only_swa_widths_for_sm121_single_pass(swa_width: int) -> None:
    """GLM-only exact widths (2051, 2112) must not select or race single-pass on DSV4."""
    for cache_format in ("deepseek_v4", None):
        assert (
            _should_use_sm121_single_pass_decode(
                rows=32,
                heads=64,
                swa_width=swa_width,
                indexed_width=512,
                swa_page_size=64,
                indexed_page_size=64,
                compute_capability=(12, 1),
                cache_format=cache_format,
            )
            is False
        )
    query = _decode_query(
        heads=64,
        rows=32,
        swa_width=swa_width,
        indexed_width=512,
        cache_format="deepseek_v4",
    )
    assert _decode_single_pass_supported(query, SM121) is False
    assert _single_pass(query, SM121) is False
    assert TUNING.default_config(query, SM121).single_pass is False
    assert {cfg.single_pass for _, cfg in TUNING.choices(query, SM121)} == {False}
    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="fp8",
        v41_heads_per_block=16,
    )
    with pytest.raises(ValueError, match="does not match the declared query"):
        TUNING.validate_config(query, sp_cfg, SM121)


def test_compile_compressed_sparse_mla_resolves_device_for_bf16_single_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile_compressed_sparse_mla validates compute_mode=bf16 against the target device."""
    from types import SimpleNamespace

    from b12x.attention.compressed_sparse_mla import _preparation as prep_mod
    from b12x.preparation import device as device_mod

    query = _decode_query(
        heads=64,
        rows=16,
        swa_width=128,
        indexed_width=512,
        cache_format="deepseek_v41",
    )
    query = replace(query, compute_mode="bf16")
    sp_cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16",
        v41_heads_per_block=16,
    )
    fake_launch = (SimpleNamespace(__b12x_programs__=("fake",)),)
    monkeypatch.setattr(
        prep_mod, "_lower_launch", lambda q, c, o, **_kwargs: fake_launch
    )
    monkeypatch.setattr(prep_mod, "_lower_indexed_mapper", lambda q, c, o: None)

    monkeypatch.setattr(
        device_mod,
        "detect_device",
        lambda _dev=None: SimpleNamespace(identity=SM121),
    )
    programs = prep_mod.compile_compressed_sparse_mla.__wrapped__(
        TUNING.encode_query(query),
        TUNING.encode_config(sp_cfg),
        0,
    )
    assert programs.launch is fake_launch

    monkeypatch.setattr(
        device_mod,
        "detect_device",
        lambda _dev=None: SimpleNamespace(identity=SM120),
    )
    programs_sm120 = prep_mod.compile_compressed_sparse_mla.__wrapped__(
        TUNING.encode_query(query),
        TUNING.encode_config(sp_cfg),
        0,
    )
    assert programs_sm120.launch is fake_launch

    monkeypatch.setattr(
        device_mod,
        "detect_device",
        lambda _dev=None: SimpleNamespace(identity=SM103),
    )
    with pytest.raises(ValueError, match="does not match the declared query"):
        prep_mod.compile_compressed_sparse_mla.__wrapped__(
            TUNING.encode_query(query),
            TUNING.encode_config(sp_cfg),
            0,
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
        (plan.request(name="sm121-single-pass", prepare_call=prepare_call),)
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
    return mla.bind(plan, scratch=scratch, **bind_args), scratch


@pytest.mark.parametrize(
    (
        "cache_format",
        "heads",
        "rows",
        "swa_width",
        "indexed_width",
        "use_sink",
        "return_lse",
        "compute_mode",
    ),
    [
        ("deepseek_v41", 64, 16, 128, 512, True, True, "auto"),
        ("deepseek_v41", 64, 16, 128, 512, False, False, "bf16"),
        ("deepseek_v41", 64, 16, 128, 2048, False, True, "auto"),
        ("deepseek_v41", 128, 8, 128, 512, False, False, "auto"),
        ("deepseek_v4", 64, 16, 128, 512, False, True, "auto"),
    ],
)
@torch.inference_mode()
def test_sm121_single_pass_decode_parity_override_and_cudagraph(
    cache_format: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    use_sink: bool,
    return_lse: bool,
    compute_mode: str,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 single-pass decode default test requires SM121 GPU")

    page_size = 64
    num_swa_pages = max(4, swa_width // page_size + 2)
    num_idx_pages = max(4, indexed_width // page_size + 2)
    gen = torch.Generator(device=device).manual_seed(20261212 + heads + rows)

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
    attn_sink = (
        torch.linspace(-1.0, 0.5, heads, device=device, dtype=torch.float32)
        if use_sink
        else None
    )

    out_sp = torch.full_like(q, float("nan"))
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
        compute_mode=compute_mode,
    )
    inv = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=attn_sink,
        out=out_sp,
        return_lse=return_lse,
    )
    plan = mla.plan(caps, invocation=inv)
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
        attn_sink=attn_sink,
        return_lse=return_lse,
    )
    with PreparationSession(device=device, autotune=False, cache_dir=None) as session:
        binding, _scratch = _prepare_and_bind(
            session, plan, bind_args, run_args, out_sp
        )
        assert plan.selection.config.single_pass is True

        res_eager = mla.run(binding=binding, **run_args, out=out_sp)
        torch.cuda.synchronize()
        lse_eager = res_eager[1].clone() if return_lse else None

        # Compare against explicit split-decode override on the exact same inputs.
        split_cfg = next(
            cfg
            for _, cfg in TUNING.choices(plan.query, identity)
            if not cfg.single_pass
            and cfg.v41_compute_mode == plan.selection.config.v41_compute_mode
        )
        out_split = torch.full_like(q, float("nan"))
        split_plan = mla.plan(caps, invocation=inv, override=split_cfg)
        split_binding, _split_scratch = _prepare_and_bind(
            session, split_plan, bind_args, run_args, out_split
        )
        assert split_plan.selection.config.single_pass is False
        res_split = mla.run(binding=split_binding, **run_args, out=out_split)
        torch.cuda.synchronize()
        assert (out_sp - out_split).abs().max().item() < 2e-2
        assert torch.equal(out_sp[0], torch.zeros_like(out_sp[0]))
        if return_lse:
            torch.testing.assert_close(lse_eager, res_split[1], atol=1e-2, rtol=1e-3)

        # Reference parity on active rows.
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
            attn_sink=attn_sink,
            cache_format=cache_format,
        )
        assert (out_sp.float() - ref_out.float()).abs().max().item() < 5e-2

        # Bitwise CUDAGraph replay with live-mutated q and sequence lengths.
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                mla.run(binding=binding, **run_args, out=out_graph)
            q.mul_(0.8)
            swa_lengths[2] = 0
            idx_lengths[2] = 0
            g.replay()
            res_mut = mla.run(binding=binding, **run_args, out=out_sp)
            torch.cuda.synchronize()
            del res_mut
            assert torch.equal(out_graph, out_sp)
        finally:
            g.reset()


def test_sm121_single_pass_q_angles_precision_compatibility() -> None:
    """Single-pass fused Q-RoPE (q_angles) is only admitted when BF16 compute mode is active."""
    # DSV4 SWA-only FP8 widths (512, 1024, 2048) with q_angles_present=True stay on split decode.
    for swa_width in (512, 1024, 2048):
        q = replace(
            _decode_query(
                heads=64,
                rows=16,
                swa_width=swa_width,
                indexed_width=0,
                cache_format="deepseek_v4",
            ),
            q_angles_present=True,
        )
        assert _decode_single_pass_supported(q, SM121) is False
        assert _single_pass(q, SM121) is False
        cfg = TUNING.default_config(q, SM121)
        assert cfg.single_pass is False
        TUNING.validate_config(q, cfg, SM121)
        choices = [c for _, c in TUNING.choices(q, SM121)]
        assert cfg in choices
        assert all(not c.single_pass for c in choices)
        with pytest.raises(ValueError, match="BF16 compute mode|does not match"):
            TUNING.validate_config(
                q,
                SparseMlaConfig(
                    max_chunks_per_row=1,
                    split_chunk_size=1,
                    single_pass=True,
                    v41_compute_mode="fp8",
                ),
                SM121,
            )

    # DSV4 dual-cache FP8 widths (1024, 2048) with q_angles_present=True stay on split decode.
    for swa_width in (1024, 2048):
        q_dual_fp8 = replace(
            _decode_query(
                heads=64,
                rows=16,
                swa_width=swa_width,
                indexed_width=512,
                cache_format="deepseek_v4",
            ),
            q_angles_present=True,
        )
        assert _decode_single_pass_supported(q_dual_fp8, SM121) is False
        assert TUNING.default_config(q_dual_fp8, SM121).single_pass is False

    # DSV4 BF16 single-pass widths (128 SWA-only; 128/512 dual-cache) still allow single-pass.
    for swa_width, idx_width in ((128, 0), (128, 512), (512, 512)):
        q_bf16 = replace(
            _decode_query(
                heads=64,
                rows=16,
                swa_width=swa_width,
                indexed_width=idx_width,
                cache_format="deepseek_v4",
            ),
            q_angles_present=True,
        )
        assert _decode_single_pass_supported(q_bf16, SM121) is True
        cfg_bf16 = TUNING.default_config(q_bf16, SM121)
        assert cfg_bf16.single_pass is True
        TUNING.validate_config(q_bf16, cfg_bf16, SM121)

    # DSV4.1 decode with q_angles_present=True and compute_mode="auto" only admits BF16 single-pass.
    q_v41 = replace(
        _decode_query(
            heads=64,
            rows=16,
            swa_width=128,
            indexed_width=512,
            cache_format="deepseek_v41",
        ),
        q_angles_present=True,
    )
    cfg_v41 = TUNING.default_config(q_v41, SM121)
    assert cfg_v41.single_pass is True
    assert cfg_v41.v41_compute_mode == "bf16"
    TUNING.validate_config(q_v41, cfg_v41, SM121)
    choices_v41 = [c for _, c in TUNING.choices(q_v41, SM121)]
    assert cfg_v41 in choices_v41
    assert not any(c.single_pass and c.v41_compute_mode == "fp8" for c in choices_v41)
    with pytest.raises(ValueError, match="BF16 compute mode"):
        TUNING.validate_config(
            q_v41,
            SparseMlaConfig(
                max_chunks_per_row=1,
                split_chunk_size=1,
                single_pass=True,
                v41_compute_mode="fp8",
            ),
            SM121,
        )


@torch.inference_mode()
def test_sm121_single_pass_index_width_guard_and_v4_q_angles_gpu() -> None:
    """Verify narrow runtime indices fail fast (no OOB read) and V4 q_angles falls back to split decode."""
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip(
            "SM121 single-pass CUDA regression test requires compute capability 12.1"
        )

    torch.manual_seed(20261214)
    rows, heads, page_size = 16, 64, 64
    q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device) * 0.1
    kv_nope = torch.randn((512, 448), dtype=torch.bfloat16, device=device) * 0.1
    k_rope = torch.randn((512, 64), dtype=torch.bfloat16, device=device) * 0.1
    swa_cache = pack_compressed_sparse_mla_kv_cache_reference(
        kv_nope, k_rope, page_size=page_size
    )

    # 1. V4 SWA-only swa_width=512 with q_angles_present=True prepares on split decode cleanly.
    caps_q = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=512,
        swa_width=512,
        indexed_width=0,
        swa_page_size=page_size,
        cache_format="deepseek_v4",
        mode="decode",
        compute_mode="auto",
    )
    inv_q = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        out=torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device),
        q_angles_present=True,
    )
    plan_q = mla.plan(caps_q, invocation=inv_q)
    assert plan_q.contract.default_config(plan_q.query, identity).single_pass is False

    # 2. V4 SWA-only swa_width=1024 single-pass rejects narrow (16, 512) indices at bind & run.
    caps_sp = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=1024,
        swa_width=1024,
        indexed_width=0,
        swa_page_size=page_size,
        cache_format="deepseek_v4",
        mode="decode",
        compute_mode="auto",
    )
    inv_sp = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        out=torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device),
    )
    plan_sp = mla.plan(caps_sp, invocation=inv_sp)
    assert plan_sp.contract.default_config(plan_sp.query, identity).single_pass is True

    # 3. Dual-cache V4.1 single-pass also rejects narrow indexed_indices at bind & run.
    v41_swa_kv = torch.randn((128, 512), dtype=torch.bfloat16, device=device) * 0.1
    v41_idx_kv = torch.randn((512, 512), dtype=torch.bfloat16, device=device) * 0.1
    v41_swa_cache = pack_deepseek_v41_cache_reference(
        v41_swa_kv, page_size=page_size, cache_kind="swa"
    )
    v41_idx_cache = pack_deepseek_v41_cache_reference(
        v41_idx_kv, page_size=page_size, cache_kind="indexed"
    )
    caps_dual = mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=128 + 512,
        swa_width=128,
        indexed_width=512,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        max_page_table_width=8,
        cache_format="deepseek_v41",
        mode="decode",
        compute_mode="auto",
    )
    inv_dual = mla.invocation_from_tensors(
        q=q,
        swa_k_cache=v41_swa_cache,
        indexed_k_cache=v41_idx_cache,
        out=torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device),
    )
    plan_dual = mla.plan(caps_dual, invocation=inv_dual)
    assert (
        plan_dual.contract.default_config(plan_dual.query, identity).single_pass is True
    )

    dummy = lambda _st: PreparedCall(run=lambda: None)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan_q.request(name="v4-q-angles-split", prepare_call=dummy),
                plan_sp.request(name="v4-sp-width-guard", prepare_call=dummy),
                plan_dual.request(name="v41-dual-width-guard", prepare_call=dummy),
            )
        )
        st_q = plan_q.prepared.state
        st_sp = plan_sp.prepared.state
        st_dual = plan_dual.prepared.state
        assert st_q.uses_q_angles is False
        assert st_sp.config.single_pass is True
        assert st_dual.config.single_pass is True

        idx_512 = (
            torch.arange(512, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, 512)
            .contiguous()
        )
        lens_512 = torch.full((rows,), 512, dtype=torch.int32, device=device)
        sc_q = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_q.scratch_specs()
        )
        out_q = torch.full(
            (rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        b_q = st_q.bind(
            plan_q, scratch=sc_q, q=q, swa_indices=idx_512, swa_lengths=lens_512
        )
        st_q.run(b_q, swa_k_cache=swa_cache, sm_scale=512**-0.5, out=out_q)

        sc_sp = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_sp.scratch_specs()
        )
        with pytest.raises(ValueError, match="must match prepared swa_width 1024"):
            st_sp.bind(
                plan_sp, scratch=sc_sp, q=q, swa_indices=idx_512, swa_lengths=lens_512
            )
        raw_sp = st_sp.scratch_plan.bind(
            scratch=sc_sp, q=q, swa_indices=idx_512, swa_lengths=lens_512
        )
        out_sp = torch.full(
            (rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        with pytest.raises(ValueError, match="must match prepared swa_width 1024"):
            st_sp.run(raw_sp, swa_k_cache=swa_cache, sm_scale=512**-0.5, out=out_sp)

        # Valid exact-width (16, 1024) indices with live length 512 match split decode.
        idx_1024 = torch.full((rows, 1024), -1, dtype=torch.int32, device=device)
        idx_1024[:, :512] = idx_512
        b_sp = st_sp.bind(
            plan_sp, scratch=sc_sp, q=q, swa_indices=idx_1024, swa_lengths=lens_512
        )
        st_sp.run(b_sp, swa_k_cache=swa_cache, sm_scale=512**-0.5, out=out_sp)
        torch.cuda.synchronize()
        assert torch.isfinite(out_q).all()
        assert torch.isfinite(out_sp).all()
        cos = torch.nn.functional.cosine_similarity(
            out_sp.float().flatten(), out_q.float().flatten(), dim=0
        ).item()
        assert cos > 0.999

        # Dual-cache V4.1 rejects narrow indexed_indices (256 != 512) at bind and run.
        sc_dual = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_dual.scratch_specs()
        )
        idx_128 = (
            torch.arange(128, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, 128)
            .contiguous()
        )
        lens_128 = torch.full((rows,), 128, dtype=torch.int32, device=device)
        idx_256 = (
            torch.arange(256, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, 256)
            .contiguous()
        )
        lens_256 = torch.full((rows,), 256, dtype=torch.int32, device=device)
        with pytest.raises(ValueError, match="must match prepared indexed_width 512"):
            st_dual.bind(
                plan_dual,
                scratch=sc_dual,
                q=q,
                swa_indices=idx_128,
                swa_lengths=lens_128,
                indexed_indices=idx_256,
                indexed_lengths=lens_256,
            )
        raw_dual = st_dual.scratch_plan.bind(
            scratch=sc_dual,
            q=q,
            swa_indices=idx_128,
            swa_lengths=lens_128,
            indexed_indices=idx_256,
            indexed_lengths=lens_256,
        )
        with pytest.raises(ValueError, match="must match prepared indexed_width 512"):
            st_dual.run(
                raw_dual,
                swa_k_cache=v41_swa_cache,
                indexed_k_cache=v41_idx_cache,
                sm_scale=512**-0.5,
                out=out_sp,
            )


def _prefill_plan_cpu(
    *,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    cache_format: str,
    mode: str = "extend",
    compute_mode: str = "auto",
    q_angles_present: bool = False,
    fused_mxfp8_wo: bool = False,
    mxfp8_heads_per_group: int = 8,
):
    from types import SimpleNamespace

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
    if fused_mxfp8_wo:
        wo_out = SimpleNamespace(
            values=torch.empty(
                (rows, mxfp8_heads_per_group * 512), dtype=torch.float8_e4m3fn
            )
        )
        inv = mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa,
            indexed_k_cache=idx,
            out=None,
            mxfp8_wo_out=wo_out,
            positions=torch.zeros((rows,), dtype=torch.int32),
            cos_sin_cache=torch.zeros((rows, 64), dtype=torch.float32),
            mxfp8_heads_per_group=mxfp8_heads_per_group,
            q_angles_present=q_angles_present,
        )
    else:
        inv = mla.invocation_from_tensors(
            q=q,
            swa_k_cache=swa,
            indexed_k_cache=idx,
            out=torch.empty_like(q),
            q_angles_present=q_angles_present,
        )
    return mla.plan(caps, invocation=inv)


def test_dsv4_dual_cache_prefill_widened_swa_width_with_q_angles_cpu() -> None:
    """DSV4 BF16-QK prefill widths admit q_angles; FP8-container widths fail query validation."""
    from b12x.attention._shared.mla.prefill import dsv4_single_pass_q_angles_supported

    assert dsv4_single_pass_q_angles_supported(swa_width=0, has_indexed=True) is True
    assert dsv4_single_pass_q_angles_supported(swa_width=192, has_indexed=True) is True
    assert dsv4_single_pass_q_angles_supported(swa_width=64, has_indexed=True) is True
    assert dsv4_single_pass_q_angles_supported(swa_width=256, has_indexed=True) is True
    assert dsv4_single_pass_q_angles_supported(swa_width=128, has_indexed=False) is True
    assert dsv4_single_pass_q_angles_supported(swa_width=0, has_indexed=False) is False
    assert dsv4_single_pass_q_angles_supported(swa_width=64, has_indexed=False) is False
    assert (
        dsv4_single_pass_q_angles_supported(swa_width=512, has_indexed=False) is False
    )
    assert (
        dsv4_single_pass_q_angles_supported(swa_width=1024, has_indexed=True) is False
    )

    for dev in (SM121, SM120, SM103, None):
        for mode in ("extend", "verify", "draft_extend"):
            # Valid DSV4 BF16-QK containers: SWA-only 128 and dual-cache <= 512.
            valid_dsv4_specs = [
                (0, 512),
                (128, 0),
                (64, 512),
                (192, 512),
                (256, 512),
                (512, 512),
            ]
            for swa_width, indexed_width in valid_dsv4_specs:
                for effort in (AutotuneEffort.DEFAULT, AutotuneEffort.OFF):
                    q_valid = replace(
                        _decode_query(
                            heads=64,
                            rows=16,
                            swa_width=swa_width,
                            indexed_width=indexed_width,
                            cache_format="deepseek_v4",
                            effort=effort,
                        ),
                        mode=mode,
                        q_angles_present=True,
                    )
                    TUNING.validate_query(q_valid, dev)
                    cfg = TUNING.default_config(q_valid, dev)
                    assert cfg.single_pass is True
                    TUNING.validate_config(q_valid, cfg, dev)
                    choices = [c for _, c in TUNING.choices(q_valid, dev)]
                    assert cfg in choices

            # Unsupported DSV4 FP8 containers: SWA-only != 128 (e.g. 0, 192) and dual-cache > 512 (e.g. 1024).
            q_zero_swa_only = replace(
                _decode_query(
                    heads=64,
                    rows=16,
                    swa_width=128,
                    indexed_width=0,
                    cache_format="deepseek_v4",
                ),
                mode=mode,
                swa_width=0,
                q_angles_present=True,
            )
            with pytest.raises(ValueError, match="BF16-QK containers"):
                TUNING.validate_query(q_zero_swa_only, dev)
            for swa_width, indexed_width in ((192, 0), (1024, 512)):
                q_fp8 = replace(
                    _decode_query(
                        heads=64,
                        rows=16,
                        swa_width=swa_width,
                        indexed_width=indexed_width,
                        cache_format="deepseek_v4",
                    ),
                    mode=mode,
                    q_angles_present=True,
                )
                with pytest.raises(ValueError, match="BF16-QK containers"):
                    TUNING.validate_query(q_fp8, dev)
                with pytest.raises(ValueError, match="BF16-QK containers"):
                    _prefill_plan_cpu(
                        heads=64,
                        rows=16,
                        swa_width=swa_width,
                        indexed_width=indexed_width,
                        cache_format="deepseek_v4",
                        mode=mode,
                        q_angles_present=True,
                    )

            # DeepSeek V4.1 prefill with q_angles defaults to bf16 across all devices and efforts.
            for effort in (AutotuneEffort.DEFAULT, AutotuneEffort.OFF):
                q_v41 = replace(
                    _decode_query(
                        heads=64,
                        rows=16,
                        swa_width=192,
                        indexed_width=512,
                        cache_format="deepseek_v41",
                        effort=effort,
                    ),
                    mode=mode,
                    q_angles_present=True,
                )
                TUNING.validate_query(q_v41, dev)
                cfg_v41 = TUNING.default_config(q_v41, dev)
                assert cfg_v41.single_pass is True
                assert cfg_v41.v41_compute_mode == "bf16"
                TUNING.validate_config(q_v41, cfg_v41, dev)
                choices_v41 = [c for _, c in TUNING.choices(q_v41, dev)]
                assert cfg_v41 in choices_v41
                assert not any(c.v41_compute_mode == "fp8" for c in choices_v41)


def test_single_pass_index_width_guards_cpu() -> None:
    """CI-executable CPU checks for single-pass index width guards in _preparation and compressed_api."""
    from types import SimpleNamespace

    from b12x.attention._shared.mla.compressed_api import _run_sm120_compressed_prefill
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLABinding,
    )

    q_dual = _decode_query(
        heads=64,
        rows=16,
        swa_width=128,
        indexed_width=512,
        cache_format="deepseek_v41",
    )
    cfg_sp = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16",
    )
    cfg_split = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=256,
        single_pass=False,
        v41_compute_mode="bf16",
    )
    st_sp = _PreparedCompressedSparseMla(
        query=q_dual,
        config=cfg_sp,
        scratch_plan=None,
        launch=None,
        mapper=None,
    )
    st_split = _PreparedCompressedSparseMla(
        query=q_dual,
        config=cfg_split,
        scratch_plan=None,
        launch=None,
        mapper=None,
    )

    q_t = torch.empty((16, 64, 512), dtype=torch.bfloat16)
    lens = torch.full((16,), 128, dtype=torch.int32)
    idx_128 = torch.zeros((16, 128), dtype=torch.int32)
    idx_64 = torch.zeros((16, 64), dtype=torch.int32)
    idx_512 = torch.zeros((16, 512), dtype=torch.int32)
    idx_256 = torch.zeros((16, 256), dtype=torch.int32)

    good = B12XCompressedSparseMLABinding(
        scratch=None,
        q=q_t,
        swa_indices=idx_128,
        swa_lengths=lens,
        indexed_indices=idx_512,
        indexed_lengths=lens,
    )
    st_sp._validate_single_pass_index_widths(good)

    # Narrow swa_indices fails on single-pass, passes on split-decode wrapper.
    bad_swa = replace(good, swa_indices=idx_64)
    with pytest.raises(ValueError, match="must match prepared swa_width 128"):
        st_sp._validate_single_pass_index_widths(bad_swa)
    st_split._validate_single_pass_index_widths(bad_swa)

    # Missing or narrow indexed_indices fails on dual-cache single-pass.
    with pytest.raises(ValueError, match="indexed_indices presence"):
        st_sp._validate_single_pass_index_widths(replace(good, indexed_indices=None))
    with pytest.raises(ValueError, match="must match prepared indexed_width 512"):
        st_sp._validate_single_pass_index_widths(replace(good, indexed_indices=idx_256))

    # End-to-end wiring: bind_for_preparation and run invoke _validate_single_pass_index_widths.
    class _StubScratchPlan:
        def bind(self, **kwargs):
            return B12XCompressedSparseMLABinding(
                scratch=None,
                q=kwargs["q"],
                swa_indices=kwargs["swa_indices"],
                swa_lengths=kwargs["swa_lengths"],
                indexed_indices=kwargs.get("indexed_indices"),
                indexed_lengths=kwargs.get("indexed_lengths"),
            )

    st_wired = _PreparedCompressedSparseMla(
        query=q_dual,
        config=cfg_sp,
        scratch_plan=_StubScratchPlan(),
        launch=None,
        mapper=None,
    )
    out_t = torch.empty((16, 64, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must match prepared swa_width 128"):
        st_wired.bind_for_preparation(
            q=q_t,
            swa_indices=idx_64,
            swa_lengths=lens,
            indexed_indices=idx_512,
            indexed_lengths=lens,
        )
    with pytest.raises(ValueError, match="indexed_indices presence"):
        st_wired.bind_for_preparation(
            q=q_t,
            swa_indices=idx_128,
            swa_lengths=lens,
            indexed_indices=None,
            indexed_lengths=None,
        )
    with pytest.raises(ValueError, match="must match prepared indexed_width 512"):
        st_wired.bind_for_preparation(
            q=q_t,
            swa_indices=idx_128,
            swa_lengths=lens,
            indexed_indices=idx_256,
            indexed_lengths=lens,
        )
    with pytest.raises(ValueError, match="must match prepared swa_width 128"):
        st_wired.run(bad_swa, out=out_t)
    with pytest.raises(ValueError, match="indexed_indices presence"):
        st_wired.run(replace(good, indexed_indices=None), out=out_t)
    with pytest.raises(ValueError, match="must match prepared indexed_width 512"):
        st_wired.run(replace(good, indexed_indices=idx_256), out=out_t)

    # Direct _run_sm120_compressed_prefill rejects mismatched swa_indices / indexed_indices widths.
    fake_ws = SimpleNamespace(
        max_swa_width=128,
        max_indexed_width=512,
        output=torch.empty((16, 64, 512), dtype=torch.bfloat16),
        execution_config=SimpleNamespace(
            cache_format="deepseek_v41",
            v41_compute_mode="bf16",
            swa32_pipe=False,
        ),
    )
    with pytest.raises(ValueError, match="must match prepared swa_width 128"):
        _run_sm120_compressed_prefill(
            q3=q_t,
            swa_k_cache=torch.empty((1, 64, 656), dtype=torch.uint8),
            swa_indices=idx_64,
            swa_topk_lengths=lens,
            indexed_k_cache=None,
            indexed_indices=None,
            indexed_topk_lengths=None,
            sm_scale=1.0,
            workspace=fake_ws,
            out=fake_ws.output,
            attn_sink=None,
            return_lse=False,
            lse_scale="base2",
            swa_page_size=64,
            indexed_page_size=64,
            prepared=(object(),),
        )
    with pytest.raises(ValueError, match="must match prepared indexed_width 512"):
        _run_sm120_compressed_prefill(
            q3=q_t,
            swa_k_cache=torch.empty((1, 64, 656), dtype=torch.uint8),
            swa_indices=idx_128,
            swa_topk_lengths=lens,
            indexed_k_cache=torch.empty((1, 64, 656), dtype=torch.uint8),
            indexed_indices=idx_256,
            indexed_topk_lengths=lens,
            sm_scale=1.0,
            workspace=fake_ws,
            out=fake_ws.output,
            attn_sink=None,
            return_lse=False,
            lse_scale="base2",
            swa_page_size=64,
            indexed_page_size=64,
            prepared=(object(),),
        )


def test_retained_q_angles_stride_validation_cpu() -> None:
    """Retained q_angles must be contiguous with stride (64, 1); reject stride 68 and stride 0."""
    from b12x.attention._shared.mla.prefill_mg import _normalize_q_angles
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLABinding,
    )

    rows = 16
    q_t = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
    idx_128 = torch.zeros((rows, 128), dtype=torch.int32)
    lens = torch.full((rows,), 128, dtype=torch.int32)

    q_contig = torch.randn((rows, 64), dtype=torch.float32)
    q_3d_contig = torch.randn((rows, 2, 32), dtype=torch.float32)
    q_stride68 = torch.randn((rows, 68), dtype=torch.float32)[:, :64]
    q_expanded = torch.randn((1, 64), dtype=torch.float32).expand(rows, 64)
    q_3d_expanded = torch.randn((1, 2, 32), dtype=torch.float32).expand(rows, 2, 32)
    assert q_stride68.stride() == (68, 1)
    assert q_expanded.stride() == (0, 1)
    assert q_3d_expanded.stride() == (0, 32, 1)

    # _normalize_q_angles(require_contiguous=True) accepts contiguous, rejects stride 68 / 0.
    _normalize_q_angles(
        q_contig, num_tokens=rows, device=torch.device("cpu"), require_contiguous=True
    )
    _normalize_q_angles(
        q_3d_contig,
        num_tokens=rows,
        device=torch.device("cpu"),
        require_contiguous=True,
    )
    for bad in (q_stride68, q_expanded, q_3d_expanded):
        with pytest.raises(ValueError, match="must be contiguous"):
            _normalize_q_angles(
                bad,
                num_tokens=rows,
                device=torch.device("cpu"),
                require_contiguous=True,
            )

    # _PreparedCompressedSparseMla rejects stride 68 and expanded stride 0 at bind and run.
    query = replace(
        _decode_query(
            heads=64,
            rows=rows,
            swa_width=128,
            indexed_width=0,
            cache_format="deepseek_v4",
        ),
        q_angles_present=True,
    )
    cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="fp8",
    )

    class _StubScratchPlan:
        def bind(self, **kwargs):
            return B12XCompressedSparseMLABinding(
                scratch=None,
                q=kwargs["q"],
                swa_indices=kwargs["swa_indices"],
                swa_lengths=kwargs["swa_lengths"],
                q_angles=kwargs.get("q_angles"),
            )

    st = _PreparedCompressedSparseMla(
        query=query,
        config=cfg,
        scratch_plan=_StubScratchPlan(),
        launch=None,
        mapper=None,
    )
    assert st.uses_q_angles is True
    st.bind_for_preparation(
        q=q_t, swa_indices=idx_128, swa_lengths=lens, q_angles=q_contig
    )
    st.bind_for_preparation(
        q=q_t, swa_indices=idx_128, swa_lengths=lens, q_angles=q_3d_contig
    )
    for bad in (q_stride68, q_expanded, q_3d_expanded):
        with pytest.raises(ValueError, match="must be contiguous"):
            st.bind_for_preparation(
                q=q_t, swa_indices=idx_128, swa_lengths=lens, q_angles=bad
            )
        raw_binding = B12XCompressedSparseMLABinding(
            scratch=None,
            q=q_t,
            swa_indices=idx_128,
            swa_lengths=lens,
            q_angles=bad,
        )
        out_t = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="must be contiguous"):
            st.run(raw_binding, out=out_t)


def test_retained_inv_rope_angles_stride_validation_cpu() -> None:
    """Retained inv_rope_angles must be contiguous with stride (64, 1) across prepared MG and H24 paths."""
    from b12x.attention._shared.mla.h24_decode import _normalize_angles
    from b12x.attention._shared.mla.h24_prefill import (
        H24PrefillLaunch,
        _normalize_mxfp8_outputs,
        launch_h24_prefill,
    )
    from b12x.attention._shared.mla.prefill_mg import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        run_unified_prefill_mg,
    )
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLABinding,
    )

    rows = 16
    a_contig = torch.randn((rows, 64), dtype=torch.float32)
    a_3d_contig = torch.randn((rows, 2, 32), dtype=torch.float32)
    a_interleaved = torch.randn((rows, 32, 2), dtype=torch.float32)
    a_stride68 = torch.randn((rows, 68), dtype=torch.float32)[:, :64]
    a_expanded = torch.randn((1, 64), dtype=torch.float32).expand(rows, 64)
    a_3d_expanded = torch.randn((1, 2, 32), dtype=torch.float32).expand(rows, 2, 32)
    assert a_stride68.stride() == (68, 1)
    assert a_expanded.stride() == (0, 1)
    assert a_3d_expanded.stride() == (0, 32, 1)

    # _PreparedCompressedSparseMla.run rejects non-contiguous inv_rope_angles even when q_angles_present=False.
    query = replace(
        _decode_query(
            heads=64,
            rows=rows,
            swa_width=128,
            indexed_width=0,
            cache_format="deepseek_v41",
        ),
        mode="extend",
        output_mode="internal",
        q_angles_present=False,
        mxfp8_inv_rope_heads_per_group=8,
    )
    cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16",
    )
    st = _PreparedCompressedSparseMla(
        query=query,
        config=cfg,
        scratch_plan=None,
        launch=None,
        mapper=None,
    )
    assert st.uses_q_angles is False
    assert st.uses_mxfp8_inv_rope_out is True

    q_t = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
    idx_t = torch.zeros((rows, 128), dtype=torch.int32)
    lens_t = torch.full((rows,), 128, dtype=torch.int32)
    binding = B12XCompressedSparseMLABinding(
        scratch=None,
        q=q_t,
        swa_indices=idx_t,
        swa_lengths=lens_t,
    )
    mxfp8_vals = torch.empty((8, rows, 8 * 512), dtype=torch.float8_e4m3fn)
    mxfp8_sc = torch.empty((8, 1, 32, 32, 4, 4), dtype=torch.uint8)
    for bad in (a_stride68, a_expanded, a_3d_expanded):
        with pytest.raises(ValueError, match="must be contiguous"):
            st.run(
                binding,
                out_mxfp8_values=mxfp8_vals,
                out_mxfp8_scale_mma=mxfp8_sc,
                inv_rope_angles=bad,
            )

    # Retained prefill_mg rejects non-contiguous inv_rope_angles when prepared is not None.
    kv_t = torch.empty((2, 64 * 528), dtype=torch.uint8)
    for bad in (a_stride68, a_expanded, a_3d_expanded):
        with pytest.raises(ValueError, match="must be contiguous"):
            run_unified_prefill_mg(
                q=q_t,
                kv_cache=kv_t,
                topk_indices=idx_t,
                sm_scale=512**-0.5,
                compute_mode=ComputeMode.BF16,
                model_type=ModelType.DSV41,
                scale_format=ScaleFormat.NVFP4_E4M3,
                topk_length=lens_t,
                page_block_size=64,
                output=None,
                out_mxfp8_values=mxfp8_vals,
                out_mxfp8_scale_mma=mxfp8_sc,
                inv_rope_angles=bad,
                mxfp8_heads_per_group=8,
                prepared=(object(),),
            )

    # H24 angle normalization and prepared launch_h24_prefill enforce contiguous stride (64, 1).
    _normalize_angles(a_contig, rows, require_contiguous=True)
    _normalize_angles(a_3d_contig, rows, require_contiguous=True)
    h24_vals = torch.empty((3, rows, 8 * 512), dtype=torch.float8_e4m3fn)
    h24_sc = torch.empty((3, 1, 32, 32, 4, 4), dtype=torch.uint8)
    _normalize_mxfp8_outputs(
        h24_vals,
        h24_sc,
        a_contig,
        num_tokens=rows,
        device=torch.device("cpu"),
        mxfp8_heads_per_group=8,
        require_contiguous=True,
    )
    for bad in (a_stride68, a_expanded, a_3d_expanded):
        with pytest.raises(ValueError, match="must be contiguous"):
            _normalize_angles(bad, rows, require_contiguous=True)
        with pytest.raises(ValueError, match="must be contiguous"):
            _normalize_mxfp8_outputs(
                h24_vals,
                h24_sc,
                bad,
                num_tokens=rows,
                device=torch.device("cpu"),
                mxfp8_heads_per_group=8,
                require_contiguous=True,
            )

    q_h24 = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    lse_h24 = torch.empty((rows, 24), dtype=torch.float32)
    sink_h24 = torch.zeros((24,), dtype=torch.float32)
    kv_flat = torch.empty((2 * 64 * 528,), dtype=torch.uint8)
    prep_mxfp8 = H24PrefillLaunch(
        program=object(),
        num_splits=1,
        fuse_rope=False,
        fuse_mxfp8_out=True,
        fuse_mxfp8_wo=False,
    )
    for bad in (a_stride68, a_expanded, a_3d_expanded):
        with pytest.raises(ValueError, match="must be contiguous"):
            launch_h24_prefill(
                q_h24,
                kv_flat,
                idx_t,
                lens_t,
                sink_h24,
                None,
                lse_h24,
                kv_flat,
                idx_t,
                lens_t,
                sm_scale=512**-0.5,
                latent_scale=1.0,
                page_block_size=64,
                num_tiles=2,
                topk=128,
                stride_kv_block=64 * 528,
                has_sink=True,
                has_extra=False,
                pbs_extra=64,
                num_main_tiles=2,
                extra_topk=0,
                stride_extra_kv_block=0,
                out_mxfp8_values=h24_vals,
                out_mxfp8_scale_mma=h24_sc,
                inv_rope_angles=bad,
                mxfp8_heads_per_group=8,
                prepared=prep_mxfp8,
            )
    prep_rope = H24PrefillLaunch(
        program=object(),
        num_splits=1,
        fuse_rope=True,
        fuse_mxfp8_out=False,
        fuse_mxfp8_wo=False,
        split_angles=True,
    )
    out_h24 = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="q_angles layout differs"):
        launch_h24_prefill(
            q_h24,
            kv_flat,
            idx_t,
            lens_t,
            sink_h24,
            out_h24,
            lse_h24,
            kv_flat,
            idx_t,
            lens_t,
            sm_scale=512**-0.5,
            latent_scale=1.0,
            page_block_size=64,
            num_tiles=2,
            topk=128,
            stride_kv_block=64 * 528,
            has_sink=True,
            has_extra=False,
            pbs_extra=64,
            num_main_tiles=2,
            extra_topk=0,
            stride_extra_kv_block=0,
            angles=a_interleaved,
            prepared=prep_rope,
        )


def test_fused_mxfp8_wo_does_not_advertise_or_drop_q_angles_cpu() -> None:
    """Non-H24 fused MXFP8 WO rejects q_angles at plan/bind/run; H24 DSV4.1 BF16 preserves fused Q-RoPE."""
    from types import SimpleNamespace

    from b12x.attention._shared.mla.h24_prefill import H24PrefillLaunch
    from b12x.attention._shared.mla.prefill_mg import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        run_unified_prefill_mg,
    )
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLABinding,
    )

    class _StubScratchPlan:
        def bind(self, **kwargs):
            return B12XCompressedSparseMLABinding(
                scratch=None,
                q=kwargs["q"],
                swa_indices=kwargs["swa_indices"],
                swa_lengths=kwargs["swa_lengths"],
                indexed_indices=kwargs.get("indexed_indices"),
                indexed_lengths=kwargs.get("indexed_lengths"),
                q_angles=kwargs.get("q_angles"),
            )

    # 1. Non-H24 (64-head DSV4.1 and 24-head DSV4) fused_mxfp8_wo + q_angles fails query validation and plan().
    for cache_format, heads in (("deepseek_v41", 64), ("deepseek_v4", 24)):
        bad_query = replace(
            _decode_query(
                heads=heads,
                rows=16,
                swa_width=128,
                indexed_width=512,
                cache_format=cache_format,
            ),
            mode="extend",
            output_mode="mxfp8_wo",
            fused_mxfp8_wo=True,
            mxfp8_heads_per_group=8,
            mxfp8_positions_dtype="int32",
            mxfp8_cos_sin_dtype="float32",
            mxfp8_cos_sin_stride=64,
            q_angles_present=True,
        )
        contract = contract_for_query(bad_query)
        with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
            contract.validate_query(bad_query, None)
        with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
            _prefill_plan_cpu(
                heads=heads,
                rows=16,
                swa_width=128,
                indexed_width=512,
                cache_format=cache_format,
                mode="extend",
                q_angles_present=True,
                fused_mxfp8_wo=True,
                mxfp8_heads_per_group=8,
            )

    # 2. Direct run_unified_prefill_mg reports the fused-WO Q-RoPE error in both BF16 and FP8 compute modes.
    q_t = torch.empty((16, 64, 512), dtype=torch.bfloat16)
    kv_t = torch.empty((1, 64, 656), dtype=torch.uint8)
    idx_t = torch.zeros((16, 128), dtype=torch.int32)
    lens_t = torch.full((16,), 128, dtype=torch.int32)
    q_angles = torch.randn((16, 64), dtype=torch.float32)
    for cmode in (ComputeMode.BF16, ComputeMode.FP8):
        with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
            run_unified_prefill_mg(
                q=q_t,
                kv_cache=kv_t,
                topk_indices=idx_t,
                sm_scale=512**-0.5,
                compute_mode=cmode,
                model_type=ModelType.DSV41,
                scale_format=ScaleFormat.NVFP4_E4M3,
                topk_length=lens_t,
                page_block_size=64,
                q_angles=q_angles,
                output=None,
                mxfp8_wo_out=SimpleNamespace(),
                positions=torch.zeros((16,), dtype=torch.int32),
                cos_sin_cache=torch.zeros((16, 64), dtype=torch.float32),
                mxfp8_heads_per_group=8,
            )

    # 3. Prepared non-H24 fused_mxfp8_wo plan (q_angles_present=False) rejects runtime explicit and bound q_angles.
    non_h24_plan = _prefill_plan_cpu(
        heads=64,
        rows=16,
        swa_width=128,
        indexed_width=512,
        cache_format="deepseek_v41",
        mode="extend",
        q_angles_present=False,
        fused_mxfp8_wo=True,
        mxfp8_heads_per_group=8,
    )
    q_plan = non_h24_plan.query
    c_plan = contract_for_query(q_plan).default_config(q_plan, SM121)
    st_plan = _PreparedCompressedSparseMla(
        query=q_plan,
        config=c_plan,
        scratch_plan=_StubScratchPlan(),
        launch=None,
        mapper=None,
    )
    assert st_plan.uses_q_angles is False
    pos_t = torch.zeros((16,), dtype=torch.int32)
    cs_t = torch.zeros((16, 64), dtype=torch.float32)
    idx_k_t = torch.zeros((16, 512), dtype=torch.int32)
    idx_lens_t = torch.full((16,), 512, dtype=torch.int32)
    with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
        st_plan.bind_for_preparation(
            q=q_t,
            swa_indices=idx_t,
            swa_lengths=lens_t,
            indexed_indices=idx_k_t,
            indexed_lengths=idx_lens_t,
            q_angles=q_angles,
        )
    binding_no_angles = B12XCompressedSparseMLABinding(
        scratch=None,
        q=q_t,
        swa_indices=idx_t,
        swa_lengths=lens_t,
        indexed_indices=idx_k_t,
        indexed_lengths=idx_lens_t,
        q_angles=None,
    )
    binding_with_angles = B12XCompressedSparseMLABinding(
        scratch=None,
        q=q_t,
        swa_indices=idx_t,
        swa_lengths=lens_t,
        indexed_indices=idx_k_t,
        indexed_lengths=idx_lens_t,
        q_angles=q_angles,
    )
    common_run_kwargs = dict(
        mxfp8_wo_out=SimpleNamespace(),
        positions=pos_t,
        cos_sin_cache=cs_t,
        mxfp8_heads_per_group=8,
        indexed_k_cache=kv_t,
        indexed_page_size=q_plan.indexed_page_size,
    )
    with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
        st_plan.run(binding_no_angles, q_angles=q_angles, **common_run_kwargs)
    with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
        st_plan.run(binding_with_angles, **common_run_kwargs)

    # 4. H24 (24-head DSV4.1) fused_mxfp8_wo + q_angles validates, selects BF16 across all devices, and preserves uses_q_angles.
    for indexed_width in (0, 512):
        h24_plan = _prefill_plan_cpu(
            heads=24,
            rows=16,
            swa_width=128,
            indexed_width=indexed_width,
            cache_format="deepseek_v41",
            mode="extend",
            q_angles_present=True,
            fused_mxfp8_wo=True,
            mxfp8_heads_per_group=8,
        )
        h24_contract = contract_for_query(h24_plan.query)
        for dev in (SM121, SM120, SM103, None):
            for effort in (AutotuneEffort.DEFAULT, AutotuneEffort.OFF):
                h24_q = replace(h24_plan.query, autotune_effort=effort)
                h24_contract.validate_query(h24_q, dev)
                h24_cfg = h24_contract.default_config(h24_q, dev)
                assert h24_cfg.single_pass is True
                assert h24_cfg.v41_compute_mode == "bf16"
                h24_contract.validate_config(h24_q, h24_cfg, dev)
                h24_choices = [c for _, c in h24_contract.choices(h24_q, dev)]
                assert h24_cfg in h24_choices
                assert not any(c.v41_compute_mode == "fp8" for c in h24_choices)

    h24_launch = H24PrefillLaunch(
        program=object(),
        num_splits=1,
        fuse_rope=True,
        fuse_mxfp8_out=False,
        fuse_mxfp8_wo=True,
    )
    h24_q_dual = _prefill_plan_cpu(
        heads=24,
        rows=16,
        swa_width=128,
        indexed_width=512,
        cache_format="deepseek_v41",
        mode="extend",
        q_angles_present=True,
        fused_mxfp8_wo=True,
        mxfp8_heads_per_group=8,
    ).query
    h24_cfg_dual = contract_for_query(h24_q_dual).default_config(h24_q_dual, SM120)
    st_h24 = _PreparedCompressedSparseMla(
        query=h24_q_dual,
        config=h24_cfg_dual,
        scratch_plan=_StubScratchPlan(),
        launch=(h24_launch,),
        mapper=None,
    )
    assert st_h24.uses_q_angles is True
    q_h24 = torch.empty((16, 24, 512), dtype=torch.bfloat16)
    st_h24.bind_for_preparation(
        q=q_h24,
        swa_indices=idx_t,
        swa_lengths=lens_t,
        indexed_indices=idx_k_t,
        indexed_lengths=idx_lens_t,
        q_angles=q_angles,
    )
    bad_q_angles = torch.randn((16, 68), dtype=torch.float32)[:, :64]
    with pytest.raises(ValueError, match="must be contiguous"):
        st_h24.bind_for_preparation(
            q=q_h24,
            swa_indices=idx_t,
            swa_lengths=lens_t,
            indexed_indices=idx_k_t,
            indexed_lengths=idx_lens_t,
            q_angles=bad_q_angles,
        )
    h24_binding_bad = B12XCompressedSparseMLABinding(
        scratch=None,
        q=q_h24,
        swa_indices=idx_t,
        swa_lengths=lens_t,
        indexed_indices=idx_k_t,
        indexed_lengths=idx_lens_t,
        q_angles=bad_q_angles,
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        st_h24.run(h24_binding_bad, **common_run_kwargs)

    # H24 fused_mxfp8_wo without q_angles_present rejects unexpected runtime q_angles.
    h24_no_rope_q = replace(h24_q_dual, q_angles_present=False)
    h24_no_rope_launch = H24PrefillLaunch(
        program=object(),
        num_splits=1,
        fuse_rope=False,
        fuse_mxfp8_out=False,
        fuse_mxfp8_wo=True,
    )
    st_h24_no_rope = _PreparedCompressedSparseMla(
        query=h24_no_rope_q,
        config=h24_cfg_dual,
        scratch_plan=_StubScratchPlan(),
        launch=(h24_no_rope_launch,),
        mapper=None,
    )
    assert st_h24_no_rope.uses_q_angles is False
    with pytest.raises(ValueError, match="does not support fused Q-RoPE"):
        st_h24_no_rope.bind_for_preparation(
            q=q_h24,
            swa_indices=idx_t,
            swa_lengths=lens_t,
            indexed_indices=idx_k_t,
            indexed_lengths=idx_lens_t,
            q_angles=q_angles,
        )


def test_compile_only_and_replay_angle_strides_and_eager_jit_cpu(monkeypatch) -> None:
    """Compile-only and retained replay require canonical stride 64 while eager JIT retains stride 68."""
    from types import SimpleNamespace

    from b12x._lib.compile_plan import compile_only_launches
    from b12x.attention._shared.mla import h24_prefill, prefill_mg
    from b12x.attention._shared.mla.h24_prefill import (
        H24PrefillLaunch,
        launch_h24_prefill,
    )
    from b12x.attention._shared.mla.prefill_mg import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        run_unified_prefill_mg,
    )

    rows = 16
    a_64 = torch.randn((rows, 64), dtype=torch.float32)
    a_68 = torch.randn((rows, 68), dtype=torch.float32)[:, :64]
    assert a_64.stride() == (64, 1)
    assert a_68.stride() == (68, 1)

    # Mock CUDA stream and kernel launch boundaries for pure-CPU dispatch validation.
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(prefill_mg, "_to_cute", lambda t, *a, **k: t)
    monkeypatch.setattr(prefill_mg, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(
        prefill_mg,
        "b12x_launch",
        lambda _entry, *, compile_spec, compile_args, runtime_args: (
            "compiled",
            compile_spec,
        ),
    )
    monkeypatch.setattr(
        prefill_mg, "run_compiled", lambda prog, args: ("replayed", prog)
    )
    from b12x._lib import compiler as b12x_compiler

    monkeypatch.setattr(h24_prefill, "_prefill_runtime_args", lambda *a, **k: ())
    monkeypatch.setattr(
        h24_prefill, "sm120_consumer_pdl_enabled", lambda *a, **k: False
    )
    monkeypatch.setattr(
        b12x_compiler,
        "launch",
        lambda _entry, *, compile_spec, compile_args, runtime_args: (
            "compiled_h24",
            compile_spec,
        ),
    )
    monkeypatch.setattr(
        b12x_compiler, "run_compiled", lambda prog, args: ("replayed_h24", prog)
    )

    q_mg = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
    kv_mg = torch.empty((2, 64 * 528), dtype=torch.uint8)
    idx_mg = torch.zeros((rows, 128), dtype=torch.int32)
    lens_mg = torch.full((rows,), 128, dtype=torch.int32)
    out_mg = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
    lse_mg = torch.empty((rows, 16), dtype=torch.float32)
    mxfp8_vals = torch.empty((2, rows, 8 * 512), dtype=torch.float8_e4m3fn)
    mxfp8_sc = torch.empty((2, 1, 32, 32, 4, 4), dtype=torch.uint8)

    # 1. MG q_angles: eager stride 68 succeeds; compile-only rejects 68; 64->64 passes; 64->68 fails.
    mg_rope_kw = dict(
        q=q_mg,
        kv_cache=kv_mg,
        topk_indices=idx_mg,
        sm_scale=512**-0.5,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        topk_length=lens_mg,
        page_block_size=64,
        output=out_mg,
        lse_out=lse_mg,
    )
    assert run_unified_prefill_mg(q_angles=a_68, **mg_rope_kw) is not None
    with compile_only_launches():
        compiled_mg_64 = run_unified_prefill_mg(q_angles=a_64, **mg_rope_kw)
        with pytest.raises(ValueError, match="must be contiguous"):
            run_unified_prefill_mg(q_angles=a_68, **mg_rope_kw)
    assert (
        run_unified_prefill_mg(q_angles=a_64, prepared=compiled_mg_64, **mg_rope_kw)
        is not None
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        run_unified_prefill_mg(q_angles=a_68, prepared=compiled_mg_64, **mg_rope_kw)

    # 2. MG inv_rope_angles: eager stride 68 succeeds; compile-only rejects 68; 64->64 passes; 64->68 fails.
    mg_inv_kw = dict(
        q=q_mg,
        kv_cache=kv_mg,
        topk_indices=idx_mg,
        sm_scale=512**-0.5,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        topk_length=lens_mg,
        page_block_size=64,
        output=None,
        lse_out=lse_mg,
        out_mxfp8_values=mxfp8_vals,
        out_mxfp8_scale_mma=mxfp8_sc,
        mxfp8_heads_per_group=8,
    )
    assert run_unified_prefill_mg(inv_rope_angles=a_68, **mg_inv_kw) is not None
    with compile_only_launches():
        compiled_mg_inv_64 = run_unified_prefill_mg(inv_rope_angles=a_64, **mg_inv_kw)
        with pytest.raises(ValueError, match="must be contiguous"):
            run_unified_prefill_mg(inv_rope_angles=a_68, **mg_inv_kw)
    assert (
        run_unified_prefill_mg(
            inv_rope_angles=a_64, prepared=compiled_mg_inv_64, **mg_inv_kw
        )
        is not None
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        run_unified_prefill_mg(
            inv_rope_angles=a_68, prepared=compiled_mg_inv_64, **mg_inv_kw
        )

    # 3. H24 prefill q_angles and inv_rope_angles: eager 68 passes; compile-only rejects 68;
    #    64->64 passes; 64->68 fails; synthetic stride-68 handle rejects 68->64 and 68->68.
    q_h24 = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    out_h24 = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    lse_h24 = torch.empty((rows, 24), dtype=torch.float32)
    sink_h24 = torch.zeros((24,), dtype=torch.float32)
    kv_flat = torch.empty((2 * 64 * 528,), dtype=torch.uint8)
    h24_vals = torch.empty((3, rows, 8 * 512), dtype=torch.float8_e4m3fn)
    h24_sc = torch.empty((3, 1, 32, 32, 4, 4), dtype=torch.uint8)

    h24_base_args = (
        q_h24,
        kv_flat,
        idx_mg,
        lens_mg,
        sink_h24,
        out_h24,
        lse_h24,
        kv_flat,
        idx_mg,
        lens_mg,
    )
    h24_base_kw = dict(
        sm_scale=512**-0.5,
        latent_scale=1.0,
        page_block_size=64,
        num_tiles=2,
        topk=128,
        stride_kv_block=64 * 528,
        has_sink=True,
        has_extra=False,
        pbs_extra=64,
        num_main_tiles=2,
        extra_topk=0,
        stride_extra_kv_block=0,
        num_splits=1,
    )
    assert launch_h24_prefill(*h24_base_args, angles=a_68, **h24_base_kw) is not None
    with compile_only_launches():
        h24_prep_64 = launch_h24_prefill(*h24_base_args, angles=a_64, **h24_base_kw)
        assert isinstance(h24_prep_64, H24PrefillLaunch)
        assert h24_prep_64.angles_stride0 == 64
        with pytest.raises(ValueError, match="must be contiguous"):
            launch_h24_prefill(*h24_base_args, angles=a_68, **h24_base_kw)
    assert (
        launch_h24_prefill(
            *h24_base_args, angles=a_64, prepared=h24_prep_64, **h24_base_kw
        )
        is not None
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        launch_h24_prefill(
            *h24_base_args, angles=a_68, prepared=h24_prep_64, **h24_base_kw
        )
    h24_prep_68 = replace(h24_prep_64, angles_stride0=68)
    with pytest.raises(ValueError, match="differs from prepared stride 68"):
        launch_h24_prefill(
            *h24_base_args, angles=a_64, prepared=h24_prep_68, **h24_base_kw
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        launch_h24_prefill(
            *h24_base_args, angles=a_68, prepared=h24_prep_68, **h24_base_kw
        )

    h24_mxfp8_args = (
        q_h24,
        kv_flat,
        idx_mg,
        lens_mg,
        sink_h24,
        None,
        lse_h24,
        kv_flat,
        idx_mg,
        lens_mg,
    )
    h24_mxfp8_kw = {
        **h24_base_kw,
        "out_mxfp8_values": h24_vals,
        "out_mxfp8_scale_mma": h24_sc,
        "mxfp8_heads_per_group": 8,
    }
    assert (
        launch_h24_prefill(*h24_mxfp8_args, inv_rope_angles=a_68, **h24_mxfp8_kw)
        is not None
    )
    with compile_only_launches():
        h24_inv_64 = launch_h24_prefill(
            *h24_mxfp8_args, inv_rope_angles=a_64, **h24_mxfp8_kw
        )
        assert isinstance(h24_inv_64, H24PrefillLaunch)
        assert h24_inv_64.inv_rope_angles_stride0 == 64
        with pytest.raises(ValueError, match="must be contiguous"):
            launch_h24_prefill(*h24_mxfp8_args, inv_rope_angles=a_68, **h24_mxfp8_kw)
    assert (
        launch_h24_prefill(
            *h24_mxfp8_args,
            inv_rope_angles=a_64,
            prepared=h24_inv_64,
            **h24_mxfp8_kw,
        )
        is not None
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        launch_h24_prefill(
            *h24_mxfp8_args,
            inv_rope_angles=a_68,
            prepared=h24_inv_64,
            **h24_mxfp8_kw,
        )
    h24_inv_68 = replace(h24_inv_64, inv_rope_angles_stride0=68)
    with pytest.raises(ValueError, match="differs from prepared stride 68"):
        launch_h24_prefill(
            *h24_mxfp8_args,
            inv_rope_angles=a_64,
            prepared=h24_inv_68,
            **h24_mxfp8_kw,
        )


def test_prepared_fused_mxfp8_wo_rejects_absent_scale_rows_cpu(monkeypatch) -> None:
    """Prepared H24 and MG fused-WO replay rejects scale_rows=None instead of aliasing scale_mma."""
    from types import SimpleNamespace

    from b12x._lib.compile_plan import compile_only_launches
    from b12x._lib.scratch_layout import (
        wo_mxfp8_row_storage_shapes,
        wo_mxfp8_row_views_from_bases,
    )
    from b12x.attention._shared.mla import h24_prefill, prefill_mg
    from b12x.attention._shared.mla.h24_prefill import (
        H24PrefillLaunch,
        launch_h24_prefill,
    )
    from b12x.attention._shared.mla.prefill_mg import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        run_unified_prefill_mg,
    )
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLABinding,
    )

    rows = 16
    groups = 3
    hpg = 8
    group_width = hpg * 512
    val_shape, sr_shape, sm_shape = wo_mxfp8_row_storage_shapes(
        tokens=rows, groups=groups, group_width=group_width
    )
    vals, scale_rows, scale_mma = wo_mxfp8_row_views_from_bases(
        torch.empty(val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(sr_shape, dtype=torch.uint8),
        torch.empty(sm_shape, dtype=torch.uint8),
        m=rows,
        k=group_width,
        num_groups=groups,
    )
    wo_with_rows = SimpleNamespace(
        values=vals, scale_rows=scale_rows, scale_mma=scale_mma
    )
    wo_without_rows = SimpleNamespace(values=vals, scale_rows=None, scale_mma=scale_mma)

    from b12x._lib import compiler as b12x_compiler

    monkeypatch.setattr(h24_prefill, "_prefill_runtime_args", lambda *a, **k: ())
    monkeypatch.setattr(
        h24_prefill, "sm120_consumer_pdl_enabled", lambda *a, **k: False
    )
    monkeypatch.setattr(
        b12x_compiler,
        "launch",
        lambda _entry, *, compile_spec, compile_args, runtime_args: "compiled_h24",
    )
    monkeypatch.setattr(
        b12x_compiler, "run_compiled", lambda prog, args: ("replayed_h24", prog)
    )

    q_h24 = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    idx_t = torch.zeros((rows, 128), dtype=torch.int32)
    lens_t = torch.full((rows,), 128, dtype=torch.int32)
    sink_h24 = torch.zeros((24,), dtype=torch.float32)
    lse_h24 = torch.empty((rows, 24), dtype=torch.float32)
    kv_flat = torch.empty((2 * 64 * 528,), dtype=torch.uint8)
    pos_t = torch.zeros((rows,), dtype=torch.int32)
    cs_t = torch.zeros((rows, 64), dtype=torch.float32)
    a_64 = torch.randn((rows, 64), dtype=torch.float32)

    h24_wo_args = (
        q_h24,
        kv_flat,
        idx_t,
        lens_t,
        sink_h24,
        None,
        lse_h24,
        kv_flat,
        idx_t,
        lens_t,
    )
    h24_wo_kw = dict(
        sm_scale=512**-0.5,
        latent_scale=1.0,
        page_block_size=64,
        num_tiles=2,
        topk=128,
        stride_kv_block=64 * 528,
        has_sink=True,
        has_extra=False,
        pbs_extra=64,
        num_main_tiles=2,
        extra_topk=0,
        stride_extra_kv_block=0,
        angles=a_64,
        positions=pos_t,
        cos_sin_cache=cs_t,
        mxfp8_heads_per_group=8,
        num_splits=1,
    )
    with compile_only_launches():
        prep_with_rows = launch_h24_prefill(
            *h24_wo_args, mxfp8_wo_out=wo_with_rows, **h24_wo_kw
        )
        assert isinstance(prep_with_rows, H24PrefillLaunch)
        assert prep_with_rows.mxfp8_write_scale_rows is True
        prep_without_rows = launch_h24_prefill(
            *h24_wo_args, mxfp8_wo_out=wo_without_rows, **h24_wo_kw
        )
        assert isinstance(prep_without_rows, H24PrefillLaunch)
        assert prep_without_rows.mxfp8_write_scale_rows is False

    # Matching scale_rows presence succeeds; mismatched presence raises ValueError.
    assert (
        launch_h24_prefill(
            *h24_wo_args,
            mxfp8_wo_out=wo_with_rows,
            prepared=prep_with_rows,
            **h24_wo_kw,
        )
        is not None
    )
    with pytest.raises(ValueError, match="scale_rows presence differs"):
        launch_h24_prefill(
            *h24_wo_args,
            mxfp8_wo_out=wo_without_rows,
            prepared=prep_with_rows,
            **h24_wo_kw,
        )
    with pytest.raises(ValueError, match="scale_rows presence differs"):
        launch_h24_prefill(
            *h24_wo_args,
            mxfp8_wo_out=wo_with_rows,
            prepared=prep_without_rows,
            **h24_wo_kw,
        )

    # _PreparedCompressedSparseMla.run rejects mxfp8_wo_out.scale_rows=None on prepared fused-WO plans.
    h24_plan = _prefill_plan_cpu(
        heads=24,
        rows=rows,
        swa_width=128,
        indexed_width=0,
        cache_format="deepseek_v41",
        mode="extend",
        q_angles_present=True,
        fused_mxfp8_wo=True,
        mxfp8_heads_per_group=8,
    )
    h24_cfg = contract_for_query(h24_plan.query).default_config(h24_plan.query, SM121)
    st_h24 = _PreparedCompressedSparseMla(
        query=h24_plan.query,
        config=h24_cfg,
        scratch_plan=None,
        launch=(prep_with_rows,),
        mapper=None,
    )
    binding = B12XCompressedSparseMLABinding(
        scratch=None,
        q=q_h24,
        swa_indices=idx_t,
        swa_lengths=lens_t,
        q_angles=a_64,
    )
    with pytest.raises(ValueError, match="requires mxfp8_wo_out.scale_rows"):
        st_h24.run(
            binding,
            mxfp8_wo_out=wo_without_rows,
            positions=pos_t,
            cos_sin_cache=cs_t,
            mxfp8_heads_per_group=8,
        )

    # Direct MG retained fused-WO preserves matching scale_rows=None specialization and rejects mismatches.
    from b12x.attention._shared.mla.prefill_mg import PrefillMgLaunch

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(prefill_mg, "_to_cute", lambda t, *a, **k: t)
    monkeypatch.setattr(prefill_mg, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(
        prefill_mg,
        "b12x_launch",
        lambda _entry, *, compile_spec, compile_args, runtime_args: "compiled_mg",
    )
    monkeypatch.setattr(
        prefill_mg, "run_compiled", lambda prog, args: ("replayed_mg", prog)
    )

    q_mg = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
    kv_mg = torch.empty((2, 64 * 528), dtype=torch.uint8)
    lse_mg = torch.empty((rows, 16), dtype=torch.float32)
    mg_val_shape, mg_sr_shape, mg_sm_shape = wo_mxfp8_row_storage_shapes(
        tokens=rows, groups=2, group_width=group_width
    )
    mg_vals, mg_scale_rows, mg_scale_mma = wo_mxfp8_row_views_from_bases(
        torch.empty(mg_val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(mg_sr_shape, dtype=torch.uint8),
        torch.empty(mg_sm_shape, dtype=torch.uint8),
        m=rows,
        k=group_width,
        num_groups=2,
    )
    mg_wo_with_rows = SimpleNamespace(
        values=mg_vals, scale_rows=mg_scale_rows, scale_mma=mg_scale_mma
    )
    mg_wo_without_rows = SimpleNamespace(
        values=mg_vals, scale_rows=None, scale_mma=mg_scale_mma
    )
    mg_wo_kw = dict(
        q=q_mg,
        kv_cache=kv_mg,
        topk_indices=idx_t,
        sm_scale=512**-0.5,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        topk_length=lens_t,
        page_block_size=64,
        output=None,
        lse_out=lse_mg,
        positions=pos_t,
        cos_sin_cache=cs_t,
        mxfp8_heads_per_group=8,
    )
    with compile_only_launches():
        mg_prep_without = run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_without_rows, **mg_wo_kw
        )
        assert isinstance(mg_prep_without, PrefillMgLaunch)
        assert mg_prep_without.fuse_mxfp8_wo is True
        assert mg_prep_without.mxfp8_write_scale_rows is False
        mg_prep_with = run_unified_prefill_mg(mxfp8_wo_out=mg_wo_with_rows, **mg_wo_kw)
        assert isinstance(mg_prep_with, PrefillMgLaunch)
        assert mg_prep_with.mxfp8_write_scale_rows is True
    assert (
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_without_rows, prepared=mg_prep_without, **mg_wo_kw
        )
        is not None
    )
    assert (
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_with_rows, prepared=mg_prep_with, **mg_wo_kw
        )
        is not None
    )
    with pytest.raises(ValueError, match="scale_rows presence differs"):
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_with_rows, prepared=mg_prep_without, **mg_wo_kw
        )
    with pytest.raises(ValueError, match="scale_rows presence differs"):
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_without_rows, prepared=mg_prep_with, **mg_wo_kw
        )
    with pytest.raises(ValueError, match="recorded specialization metadata"):
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_without_rows, prepared=object(), **mg_wo_kw
        )
    with pytest.raises(ValueError, match="recorded specialization metadata"):
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_with_rows, prepared=object(), **mg_wo_kw
        )

    # Explicitly overlapping scale_rows and scale_mma views are rejected; disjoint slices of one backing tensor succeed.
    phys_u8 = scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8).reshape(-1)
    sr_nbytes = int(scale_rows.numel())
    overlapping_sr = phys_u8[:sr_nbytes].view(scale_rows.shape)
    wo_overlapping = SimpleNamespace(
        values=vals, scale_rows=overlapping_sr, scale_mma=scale_mma
    )
    with pytest.raises(ValueError, match="must not overlap in storage"):
        launch_h24_prefill(
            *h24_wo_args,
            mxfp8_wo_out=wo_overlapping,
            prepared=prep_with_rows,
            **h24_wo_kw,
        )
    with pytest.raises(ValueError, match="must not overlap in storage"):
        st_h24.run(
            binding,
            mxfp8_wo_out=wo_overlapping,
            positions=pos_t,
            cos_sin_cache=cs_t,
            mxfp8_heads_per_group=8,
        )
    mg_phys_u8 = mg_scale_mma.permute(5, 2, 4, 0, 1, 3).view(torch.uint8).reshape(-1)
    mg_overlap_sr = mg_phys_u8[: int(mg_scale_rows.numel())].view(mg_scale_rows.shape)
    mg_wo_overlapping = SimpleNamespace(
        values=mg_vals, scale_rows=mg_overlap_sr, scale_mma=mg_scale_mma
    )
    with pytest.raises(ValueError, match="must not overlap in storage"):
        run_unified_prefill_mg(
            mxfp8_wo_out=mg_wo_overlapping, prepared=mg_prep_with, **mg_wo_kw
        )

    # Disjoint slices from a single shared backing allocation are accepted on both H24 and MG.
    sm_nbytes = int(scale_mma.numel())
    shared_backing = torch.empty(sr_nbytes + sm_nbytes + 16, dtype=torch.uint8)
    sr_disjoint_base = shared_backing[:sr_nbytes].view(sr_shape)
    sm_offset = ((sr_nbytes + 15) // 16) * 16
    sm_disjoint_base = shared_backing[sm_offset : sm_offset + sm_nbytes].view(sm_shape)
    vals_s, sr_disjoint, sm_disjoint = wo_mxfp8_row_views_from_bases(
        torch.empty(val_shape, dtype=torch.float8_e4m3fn),
        sr_disjoint_base,
        sm_disjoint_base,
        m=rows,
        k=group_width,
        num_groups=groups,
    )
    wo_disjoint = SimpleNamespace(
        values=vals_s, scale_rows=sr_disjoint, scale_mma=sm_disjoint
    )
    assert (
        launch_h24_prefill(
            *h24_wo_args,
            mxfp8_wo_out=wo_disjoint,
            prepared=prep_with_rows,
            **h24_wo_kw,
        )
        is not None
    )


def test_h24_zero_swa_width_fused_mxfp8_wo_q_angles_rejected_cpu() -> None:
    """DSV4.1 prefill rejects swa_width=0 across all heads and fusions while preserving split decode."""
    for heads in (16, 24, 32, 64):
        # DSV4.1 split decode with swa_width=0, indexed_width=512 remains valid.
        dec_q = _decode_query(
            heads=heads,
            rows=16,
            swa_width=0,
            indexed_width=512,
            cache_format="deepseek_v41",
        )
        contract_for_query(dec_q).validate_query(dec_q, SM121)
        assert (
            contract_for_query(dec_q).default_config(dec_q, SM121).single_pass is False
        )

        # All DSV4.1 prefill modes reject swa_width=0 independently of fusion options.
        for mode in ("extend", "verify", "draft_extend"):
            for fused_mxfp8_wo in (False, True):
                for q_angles_present in (False, True):
                    with pytest.raises(ValueError, match="requires swa_width > 0"):
                        _prefill_plan_cpu(
                            heads=heads,
                            rows=16,
                            swa_width=0,
                            indexed_width=512,
                            cache_format="deepseek_v41",
                            mode=mode,
                            q_angles_present=q_angles_present,
                            fused_mxfp8_wo=fused_mxfp8_wo,
                            mxfp8_heads_per_group=8,
                        )


def test_retained_h24_decode_rejects_interleaved_angles_cpu(monkeypatch) -> None:
    """Retained H24 decode rejects interleaved (rows, 32, 2) angles while preserving eager interleaved support."""
    from types import SimpleNamespace

    from b12x._lib.compile_plan import compile_only_launches
    from b12x.attention._shared.mla import h24_decode
    from b12x.attention._shared.mla.h24_decode import launch_h24_decode
    from b12x.attention._shared.mla.kernel import (
        UnifiedDecodeLaunch,
        run_unified_decode,
    )

    rows = 8
    q_all = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    kv_flat = torch.empty((2 * 64 * 528,), dtype=torch.uint8)
    swa_idx = torch.zeros((rows, 128), dtype=torch.int32)
    swa_len = torch.full((rows,), 128, dtype=torch.int32)
    mid_out = torch.empty((rows, 24, 2, 512), dtype=torch.bfloat16)
    mid_lse = torch.empty((rows, 24, 2), dtype=torch.float32)
    a_split = torch.randn((rows, 64), dtype=torch.float32)
    a_interleaved = torch.randn((rows, 32, 2), dtype=torch.float32)

    from b12x._lib import compiler as b12x_compiler

    monkeypatch.setattr(h24_decode, "_decode_runtime_args", lambda *a, **k: ())
    monkeypatch.setattr(h24_decode, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(
        b12x_compiler,
        "launch",
        lambda _entry, *, compile_spec, compile_args, runtime_args: "compiled_decode",
    )
    monkeypatch.setattr(
        b12x_compiler, "run_compiled", lambda prog, args: ("replayed_decode", prog)
    )

    dec_args = (
        q_all,
        kv_flat,
        swa_idx,
        mid_out,
        mid_lse,
        swa_len,
        kv_flat,
        swa_idx,
        swa_len,
        512**-0.5,
        1.0,
        64,
        128,
        0,
        2,
        2,
        1,
        64 * 528,
        64,
        0,
        swa_idx,
        0,
    )

    # Eager H24 decode preserves interleaved (rows, 32, 2) support.
    assert (
        launch_h24_decode(*dec_args, has_extra=False, angles=a_interleaved) is not None
    )

    # Compile-only retains fuse_rope + split_angles on H24DecodeLaunch for both split and interleaved layouts.
    from b12x.attention._shared.mla.h24_decode import H24DecodeLaunch

    with compile_only_launches():
        prep_split = launch_h24_decode(*dec_args, has_extra=False, angles=a_split)
        assert isinstance(prep_split, H24DecodeLaunch)
        assert prep_split.fuse_rope is True
        assert prep_split.split_angles is True

        prep_interleaved = launch_h24_decode(
            *dec_args, has_extra=False, angles=a_interleaved
        )
        assert isinstance(prep_interleaved, H24DecodeLaunch)
        assert prep_interleaved.fuse_rope is True
        assert prep_interleaved.split_angles is False

        prep_no_rope = launch_h24_decode(*dec_args, has_extra=False, angles=None)
        assert isinstance(prep_no_rope, H24DecodeLaunch)
        assert prep_no_rope.fuse_rope is False

    # Matching retained replay succeeds for split, interleaved, and no-RoPE; layout or presence mismatches fail.
    assert (
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_split, _prepared=prep_split
        )
        is not None
    )
    assert (
        launch_h24_decode(
            *dec_args,
            has_extra=False,
            angles=a_interleaved,
            _prepared=prep_interleaved,
        )
        is not None
    )
    assert (
        launch_h24_decode(
            *dec_args, has_extra=False, angles=None, _prepared=prep_no_rope
        )
        is not None
    )
    with pytest.raises(ValueError, match="q_angles layout differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_interleaved, _prepared=prep_split
        )
    with pytest.raises(ValueError, match="q_angles layout differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_split, _prepared=prep_interleaved
        )
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(*dec_args, has_extra=False, angles=None, _prepared=prep_split)
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=None, _prepared=prep_interleaved
        )
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_split, _prepared=prep_no_rope
        )
    # Metadata-free raw launchers are rejected across split, interleaved, and no-RoPE replay.
    for raw_angles in (a_split, a_interleaved, None):
        with pytest.raises(ValueError, match="recorded angle specialization metadata"):
            launch_h24_decode(
                *dec_args, has_extra=False, angles=raw_angles, _prepared=object()
            )

    # Prepared run_unified_decode also rejects interleaved (rows, 32, 2) before dispatching.
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    prep_launch = UnifiedDecodeLaunch(
        traits=make_unified_traits(
            ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
        ),
        rows=rows,
        heads=24,
        topk=128,
        extra_topk=0,
        swa_page_size=64,
        indexed_page_size=None,
        max_chunks=2,
        num_chunks=2,
        num_splits=2,
        chunks_per_split=1,
        native_dsv4_h8=False,
        native_dsv4_h16=False,
        native_glm_h8=False,
        native_dsv41_fp8=False,
        v41_heads_per_block=16,
        hpb=16,
        h_blocks=1,
        h_blocks_full=1,
        rem_heads=0,
        has_extra=False,
        has_attn_sink=False,
        return_lse=False,
        sm_count=48,
        vector_q=True,
        grid_programs=(object(),),
        merge_program=object(),
        lse_program=None,
        direct_output=False,
        native_dsv41_h24=True,
        h24_fused_merge=False,
        h24_q_rope=True,
        h24_split_swa=False,
    )
    fake_ws = SimpleNamespace(max_chunks_per_row=2)
    with pytest.raises(ValueError, match="requires split"):
        run_unified_decode(
            q_all=q_all,
            swa_k_cache=torch.empty((2, 64 * 528), dtype=torch.uint8),
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            workspace=fake_ws,
            sm_scale=512**-0.5,
            swa_page_size=64,
            q_angles=a_interleaved,
            prepared=prep_launch,
        )


def test_mg_and_prepared_reject_misaligned_contiguous_angles_cpu() -> None:
    """Contiguous but 4-byte-offset angle views fail 16-byte alignment in MG and _PreparedCompressedSparseMla."""
    from b12x.attention._shared.mla.prefill_mg import _normalize_q_angles
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
    )
    from b12x.attention.compressed_sparse_mla._scratch import (
        B12XCompressedSparseMLABinding,
    )

    rows = 16
    raw = torch.empty(rows * 64 + 1, dtype=torch.float32)
    misaligned_2d = raw[1:].view(rows, 64)
    misaligned_3d = raw[1:].view(rows, 2, 32)
    assert misaligned_2d.is_contiguous() and misaligned_2d.stride() == (64, 1)
    assert misaligned_3d.is_contiguous() and misaligned_3d.stride() == (64, 32, 1)
    assert misaligned_2d.data_ptr() % 16 != 0

    for bad in (misaligned_2d, misaligned_3d):
        for req_contig in (False, True):
            for name in ("q_angles", "inv_rope_angles"):
                with pytest.raises(ValueError, match="16-byte aligned"):
                    _normalize_q_angles(
                        bad,
                        num_tokens=rows,
                        device=torch.device("cpu"),
                        require_contiguous=req_contig,
                        name=name,
                    )

    # Meta tensors bypass the data_ptr alignment check.
    meta_angles = torch.empty((rows, 64), dtype=torch.float32, device="meta")
    _normalize_q_angles(
        meta_angles,
        num_tokens=rows,
        device=torch.device("meta"),
        require_contiguous=True,
    )
    _PreparedCompressedSparseMla._validate_retained_angles(
        meta_angles, rows=rows, name="q_angles"
    )

    # _PreparedCompressedSparseMla rejects misaligned q_angles and inv_rope_angles at bind and run.
    class _StubScratchPlan:
        def bind(self, **kwargs):
            return B12XCompressedSparseMLABinding(
                scratch=None,
                q=kwargs["q"],
                swa_indices=kwargs["swa_indices"],
                swa_lengths=kwargs["swa_lengths"],
                q_angles=kwargs.get("q_angles"),
            )

    q_t = torch.empty((rows, 64, 512), dtype=torch.bfloat16)
    idx_t = torch.zeros((rows, 128), dtype=torch.int32)
    lens_t = torch.full((rows,), 128, dtype=torch.int32)
    out_t = torch.empty((rows, 64, 512), dtype=torch.bfloat16)

    q_rope = replace(
        _decode_query(
            heads=64,
            rows=rows,
            swa_width=128,
            indexed_width=0,
            cache_format="deepseek_v41",
        ),
        mode="extend",
        q_angles_present=True,
    )
    cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=1,
        single_pass=True,
        v41_compute_mode="bf16",
    )
    st_rope = _PreparedCompressedSparseMla(
        query=q_rope,
        config=cfg,
        scratch_plan=_StubScratchPlan(),
        launch=None,
        mapper=None,
    )
    for bad in (misaligned_2d, misaligned_3d):
        with pytest.raises(ValueError, match="16-byte aligned"):
            st_rope.bind_for_preparation(
                q=q_t, swa_indices=idx_t, swa_lengths=lens_t, q_angles=bad
            )
        bad_binding = B12XCompressedSparseMLABinding(
            scratch=None, q=q_t, swa_indices=idx_t, swa_lengths=lens_t, q_angles=bad
        )
        with pytest.raises(ValueError, match="16-byte aligned"):
            st_rope.run(bad_binding, out=out_t)

    q_inv = replace(
        q_rope,
        output_mode="internal",
        q_angles_present=False,
        mxfp8_inv_rope_heads_per_group=8,
    )
    st_inv = _PreparedCompressedSparseMla(
        query=q_inv,
        config=cfg,
        scratch_plan=None,
        launch=None,
        mapper=None,
    )
    binding_inv = B12XCompressedSparseMLABinding(
        scratch=None, q=q_t, swa_indices=idx_t, swa_lengths=lens_t
    )
    mxfp8_vals = torch.empty((8, rows, 8 * 512), dtype=torch.float8_e4m3fn)
    mxfp8_sc = torch.empty((8, 1, 32, 32, 4, 4), dtype=torch.uint8)
    for bad in (misaligned_2d, misaligned_3d):
        with pytest.raises(ValueError, match="16-byte aligned"):
            st_inv.run(
                binding_inv,
                out_mxfp8_values=mxfp8_vals,
                out_mxfp8_scale_mma=mxfp8_sc,
                inv_rope_angles=bad,
            )


def test_tuning_contract_matrix_invariants_cpu() -> None:
    """Every query admitted by validate_query has a valid default_config in choices across devices and efforts."""
    base_queries: dict[tuple[str, int, int, int], object] = {}
    for cache_format in ("deepseek_v4", "deepseek_v41"):
        for heads in (16, 24, 32, 64):
            for swa_width in (0, 64, 128, 192, 512, 1024):
                for indexed_width in (0, 512):
                    if swa_width == 0 and indexed_width == 0:
                        continue
                    base_queries[(cache_format, heads, swa_width, indexed_width)] = (
                        _decode_query(
                            heads=heads,
                            rows=16,
                            swa_width=swa_width,
                            indexed_width=indexed_width,
                            cache_format=cache_format,
                        )
                    )

    accepted = 0
    rejected = 0
    for (cache_format, heads, swa_width, indexed_width), base in base_queries.items():
        for mode in ("decode", "extend", "verify", "draft_extend"):
            for compute_mode in ("auto", "bf16"):
                for fused_mxfp8_wo in (False, True):
                    for q_angles_present in (False, True):
                        q_proto = replace(
                            base,
                            mode=mode,
                            compute_mode=compute_mode,
                            q_angles_present=q_angles_present,
                            output_mode="mxfp8_wo" if fused_mxfp8_wo else "provided",
                            fused_mxfp8_wo=fused_mxfp8_wo,
                            mxfp8_heads_per_group=8 if fused_mxfp8_wo else None,
                            mxfp8_positions_dtype="int32" if fused_mxfp8_wo else None,
                            mxfp8_cos_sin_dtype="float32" if fused_mxfp8_wo else None,
                            mxfp8_cos_sin_stride=64 if fused_mxfp8_wo else None,
                        )
                        contract = contract_for_query(q_proto)
                        try:
                            contract.validate_query(q_proto, None)
                        except ValueError:
                            rejected += 1
                            continue
                        for dev in (SM121, SM120, SM103, None):
                            for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT):
                                q = replace(q_proto, autotune_effort=effort)
                                cfg = contract.default_config(q, dev)
                                contract.validate_config(q, cfg, dev)
                                choices = [c for _, c in contract.choices(q, dev)]
                                assert cfg in choices
                                if effort is AutotuneEffort.OFF:
                                    assert choices == [cfg]
                                accepted += 1
    assert accepted > 0
    assert rejected > 0


def test_h24_decode_raw_observe_launchers_preserves_angle_specialization_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw H24 decode executables extracted via observe_launchers() retain angle presence and layout validation."""
    from types import SimpleNamespace

    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compile_plan import compile_only_launches
    from b12x._lib.compiler import observe_launchers
    from b12x.attention._shared.mla import h24_decode
    from b12x.attention._shared.mla.h24_decode import launch_h24_decode

    rows = 2
    q_all = torch.empty((rows, 24, 512), dtype=torch.bfloat16)
    kv_flat = torch.empty((2, 64 * 528), dtype=torch.uint8)
    swa_idx = torch.zeros((rows, 64), dtype=torch.int32)
    swa_len = torch.full((rows,), 64, dtype=torch.int32)
    mid_out = torch.empty((rows, 24, 2, 512), dtype=torch.float32)
    mid_lse = torch.empty((rows, 24, 2), dtype=torch.float32)
    a_split = torch.empty((rows, 64), dtype=torch.float32)
    a_interleaved = torch.empty((rows, 32, 2), dtype=torch.float32)

    monkeypatch.setattr(h24_decode, "_decode_runtime_args", lambda *a, **k: ())
    monkeypatch.setattr(h24_decode, "sm120_consumer_pdl_enabled", lambda *a, **k: False)

    class _FakeCompiled:
        def __init__(self, func: object, spec: object) -> None:
            self.func = func
            self.spec = spec

    monkeypatch.setattr(
        b12x_compiler,
        "compile",
        lambda func, *args, compile_spec, **kw: _FakeCompiled(func, compile_spec),
    )
    monkeypatch.setattr(
        b12x_compiler, "run_compiled", lambda prog, args: ("replayed_raw", prog)
    )

    dec_args = (
        q_all,
        kv_flat,
        swa_idx,
        mid_out,
        mid_lse,
        swa_len,
        kv_flat,
        swa_idx,
        swa_len,
        512**-0.5,
        1.0,
        64,
        128,
        0,
        2,
        2,
        1,
        64 * 528,
        64,
        0,
        swa_idx,
        0,
    )

    with compile_only_launches(), observe_launchers() as observed_split:
        launch_h24_decode(*dec_args, has_extra=False, angles=a_split)
    with compile_only_launches(), observe_launchers() as observed_interleaved:
        launch_h24_decode(*dec_args, has_extra=False, angles=a_interleaved)
    with compile_only_launches(), observe_launchers() as observed_no_rope:
        launch_h24_decode(*dec_args, has_extra=False, angles=None)

    assert len(observed_split) == 1
    assert len(observed_interleaved) == 1
    assert len(observed_no_rope) == 1
    raw_split = observed_split[0]
    raw_interleaved = observed_interleaved[0]
    raw_no_rope = observed_no_rope[0]

    # Exact matches succeed for all three raw executables (including interleaved).
    assert (
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_split, _prepared=raw_split
        )[1]
        is raw_split
    )
    assert (
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_interleaved, _prepared=raw_interleaved
        )[1]
        is raw_interleaved
    )
    assert (
        launch_h24_decode(
            *dec_args, has_extra=False, angles=None, _prepared=raw_no_rope
        )[1]
        is raw_no_rope
    )

    # All six incompatible angle presence/layout combinations are rejected.
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(*dec_args, has_extra=False, angles=None, _prepared=raw_split)
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=None, _prepared=raw_interleaved
        )
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_split, _prepared=raw_no_rope
        )
    with pytest.raises(ValueError, match="q_angles presence differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_interleaved, _prepared=raw_no_rope
        )
    with pytest.raises(ValueError, match="q_angles layout differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_interleaved, _prepared=raw_split
        )
    with pytest.raises(ValueError, match="q_angles layout differs"):
        launch_h24_decode(
            *dec_args, has_extra=False, angles=a_split, _prepared=raw_interleaved
        )


@pytest.mark.parametrize("has_extra", [False, True])
def test_prefill_mg_raw_observe_launchers_preserves_scale_rows_specialization_cpu(
    has_extra: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw MG prefill executables extracted via observe_launchers() enforce bidirectional scale_rows and mode checks."""
    from types import SimpleNamespace

    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compile_plan import compile_only_launches
    from b12x._lib.compiler import observe_launchers
    from b12x.attention._shared.mla import prefill_mg
    from b12x.attention._shared.mla.prefill_mg import run_unified_prefill_mg
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
    )
    from b12x._lib.scratch_layout import (
        wo_mxfp8_row_storage_shapes,
        wo_mxfp8_row_views_from_bases,
    )

    rows = 2
    group_width = 8 * 512
    q_mg = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
    kv_mg = torch.empty((2, 64 * 528), dtype=torch.uint8)
    idx_t = torch.zeros((rows, 64), dtype=torch.int32)
    lens_t = torch.full((rows,), 64, dtype=torch.int32)
    lse_mg = torch.empty((rows, 16), dtype=torch.float32)
    pos_t = torch.zeros((rows,), dtype=torch.int32)
    cs_t = torch.empty((16, 64), dtype=torch.float32)

    mg_val_shape, mg_sr_shape, mg_sm_shape = wo_mxfp8_row_storage_shapes(
        tokens=rows, groups=2, group_width=group_width
    )
    mg_vals, mg_scale_rows, mg_scale_mma = wo_mxfp8_row_views_from_bases(
        torch.empty(mg_val_shape, dtype=torch.float8_e4m3fn),
        torch.empty(mg_sr_shape, dtype=torch.uint8),
        torch.empty(mg_sm_shape, dtype=torch.uint8),
        m=rows,
        k=group_width,
        num_groups=2,
    )
    wo_with_rows = SimpleNamespace(
        values=mg_vals, scale_rows=mg_scale_rows, scale_mma=mg_scale_mma
    )
    wo_without_rows = SimpleNamespace(
        values=mg_vals, scale_rows=None, scale_mma=mg_scale_mma
    )

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(prefill_mg, "_to_cute", lambda t, *a, **k: t)
    monkeypatch.setattr(prefill_mg, "sm120_consumer_pdl_enabled", lambda *a, **k: False)

    class _FakeCompiled:
        def __init__(self, func: object, spec: object) -> None:
            self.func = func
            self.spec = spec

    monkeypatch.setattr(
        b12x_compiler,
        "compile",
        lambda func, *args, compile_spec, **kw: _FakeCompiled(func, compile_spec),
    )
    replayed_progs: list[object] = []
    monkeypatch.setattr(
        prefill_mg, "run_compiled", lambda prog, args: replayed_progs.append(prog)
    )

    mg_kw = dict(
        q=q_mg,
        kv_cache=kv_mg,
        topk_indices=idx_t,
        sm_scale=512**-0.5,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        topk_length=lens_t,
        page_block_size=64,
        output=None,
        lse_out=lse_mg,
        positions=pos_t,
        cos_sin_cache=cs_t,
        mxfp8_heads_per_group=8,
    )
    if has_extra:
        mg_kw.update(
            extra_kv_cache=kv_mg,
            extra_indices=idx_t,
            extra_topk_length=lens_t,
            extra_page_block_size=64,
        )

    with compile_only_launches(), observe_launchers() as observed_without:
        run_unified_prefill_mg(mxfp8_wo_out=wo_without_rows, **mg_kw)
    with compile_only_launches(), observe_launchers() as observed_with:
        run_unified_prefill_mg(mxfp8_wo_out=wo_with_rows, **mg_kw)

    assert len(observed_without) == 1
    assert len(observed_with) == 1
    raw_without = observed_without[0]
    raw_with = observed_with[0]

    # Matching scale_rows presence succeeds in both modes.
    run_unified_prefill_mg(mxfp8_wo_out=wo_without_rows, prepared=raw_without, **mg_kw)
    assert replayed_progs[-1] is raw_without
    run_unified_prefill_mg(mxfp8_wo_out=wo_with_rows, prepared=raw_with, **mg_kw)
    assert replayed_progs[-1] is raw_with

    # Mismatched scale_rows presence is rejected in BOTH directions.
    with pytest.raises(ValueError, match="scale_rows presence differs"):
        run_unified_prefill_mg(mxfp8_wo_out=wo_with_rows, prepared=raw_without, **mg_kw)
    with pytest.raises(ValueError, match="scale_rows presence differs"):
        run_unified_prefill_mg(mxfp8_wo_out=wo_without_rows, prepared=raw_with, **mg_kw)

    # Mode mismatch (BF16 output against MXFP8-WO raw launcher) is rejected.
    bf16_out = torch.empty((rows, 16, 512), dtype=torch.bfloat16)
    bf16_kw = {
        k: v
        for k, v in mg_kw.items()
        if k not in ("output", "positions", "cos_sin_cache", "mxfp8_heads_per_group")
    }
    with pytest.raises(ValueError, match="MXFP8 WO output mode differs"):
        run_unified_prefill_mg(output=bf16_out, prepared=raw_without, **bf16_kw)

    # Opposite extra-KV cache presence (single-cache vs dual-cache) must be rejected.
    opp_kw = dict(mg_kw)
    if has_extra:
        for k in (
            "extra_kv_cache",
            "extra_indices",
            "extra_topk_length",
            "extra_page_block_size",
        ):
            opp_kw.pop(k, None)
    else:
        opp_kw.update(
            extra_kv_cache=kv_mg,
            extra_indices=idx_t,
            extra_topk_length=lens_t,
            extra_page_block_size=64,
        )
    with pytest.raises(ValueError, match="extra-KV cache presence differs"):
        run_unified_prefill_mg(
            mxfp8_wo_out=wo_without_rows, prepared=raw_without, **opp_kw
        )
    with pytest.raises(ValueError, match="extra-KV cache presence differs"):
        run_unified_prefill_mg(mxfp8_wo_out=wo_with_rows, prepared=raw_with, **opp_kw)


def test_h24_and_mg_metadata_registries_use_identity_not_equality_cpu() -> None:
    """Distinct or shallow-copied callables must not inherit metadata, and cyclic GC must not deadlock."""
    import copy
    import gc

    from b12x.attention._shared.mla.h24_decode import (
        _H24_DECODE_LAUNCH_META,
        _lookup_h24_decode_meta,
        _record_h24_decode_meta,
    )
    from b12x.attention._shared.mla.prefill_mg import (
        _PREFILL_MG_LAUNCH_META,
        _lookup_prefill_mg_meta,
        _record_prefill_mg_meta,
    )

    class _EqualCallable:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, _EqualCallable)

        def __hash__(self) -> int:
            return 42

    reg_h24, other_h24 = _EqualCallable(), _EqualCallable()
    assert reg_h24 == other_h24 and reg_h24 is not other_h24
    _record_h24_decode_meta(reg_h24, fuse_rope=True, split_angles=False)
    assert _lookup_h24_decode_meta(reg_h24) == (True, False)
    assert _lookup_h24_decode_meta(other_h24) is None
    assert _lookup_h24_decode_meta(copy.copy(reg_h24)) is None

    reg_mg, other_mg = _EqualCallable(), _EqualCallable()
    _record_prefill_mg_meta(
        reg_mg,
        fuse_q_rope=False,
        fuse_mxfp8_out=False,
        fuse_mxfp8_wo=True,
        mxfp8_write_scale_rows=False,
        has_extra=True,
    )
    assert _lookup_prefill_mg_meta(reg_mg) == (False, False, True, False, True)
    assert _lookup_prefill_mg_meta(other_mg) is None
    assert _lookup_prefill_mg_meta(copy.copy(reg_mg)) is None
    # Non-weakrefable objects (and successive copy.copy chains reusing freed IDs) never retain or inherit metadata.
    from types import SimpleNamespace

    copies_h24: list[object] = []
    copies_mg: list[object] = []
    for i in range(64):
        ns_h = SimpleNamespace(tag=i)
        _record_h24_decode_meta(ns_h, fuse_rope=True, split_angles=False)
        assert _lookup_h24_decode_meta(ns_h) is None
        copies_h24.append(copy.copy(ns_h))
        ns_m = SimpleNamespace(tag=i)
        _record_prefill_mg_meta(
            ns_m,
            fuse_q_rope=False,
            fuse_mxfp8_out=False,
            fuse_mxfp8_wo=True,
            mxfp8_write_scale_rows=False,
            has_extra=True,
        )
        assert _lookup_prefill_mg_meta(ns_m) is None
        copies_mg.append(copy.copy(ns_m))
    gc.collect()
    for c in copies_h24:
        assert _lookup_h24_decode_meta(copy.copy(c)) is None
    for c in copies_mg:
        assert _lookup_prefill_mg_meta(copy.copy(c)) is None

    # Cyclic GC stress: re-entrant weakref eviction during registration must not deadlock or leak.
    class _CyclicProg:
        __slots__ = ("loop", "__weakref__")

    base_h24 = len(_H24_DECODE_LAUNCH_META)
    base_mg = len(_PREFILL_MG_LAUNCH_META)
    for i in range(2500):
        a = _CyclicProg()
        a.loop = a if i % 2 == 0 else (a, object())
        _record_h24_decode_meta(a, fuse_rope=True, split_angles=False)
        b = _CyclicProg()
        b.loop = b if i % 2 == 0 else (b, object())
        _record_prefill_mg_meta(
            b,
            fuse_q_rope=False,
            fuse_mxfp8_out=False,
            fuse_mxfp8_wo=True,
            mxfp8_write_scale_rows=False,
            has_extra=False,
        )
        del a, b
    gc.collect()
    assert len(_H24_DECODE_LAUNCH_META) == base_h24
    assert len(_PREFILL_MG_LAUNCH_META) == base_mg


def test_unified_h24_raw_interleaved_launcher_honors_recorded_split_angles_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified decode replay must consult recorded metadata for raw H24 interleaved executables."""
    from types import SimpleNamespace

    from b12x.attention._shared.mla import h24_decode
    from b12x.attention._shared.mla.kernel import (
        UnifiedDecodeLaunch,
        run_unified_decode,
    )
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    class _RawProg:
        __slots__ = ("__weakref__",)

    raw_interleaved = _RawProg()
    h24_decode._record_h24_decode_meta(
        raw_interleaved, fuse_rope=True, split_angles=False
    )

    rows = 2
    q_all = torch.empty((rows, 24, 576), dtype=torch.bfloat16)
    swa_idx = torch.zeros((rows, 128), dtype=torch.int32)
    swa_len = torch.full((rows,), 128, dtype=torch.int32)
    a_interleaved = torch.zeros((rows, 32, 2), dtype=torch.float32)
    a_split = torch.zeros((rows, 64), dtype=torch.float32)
    prep_launch = UnifiedDecodeLaunch(
        traits=make_unified_traits(
            ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
        ),
        rows=rows,
        heads=24,
        topk=128,
        extra_topk=0,
        swa_page_size=64,
        indexed_page_size=None,
        max_chunks=2,
        num_chunks=2,
        num_splits=2,
        chunks_per_split=1,
        native_dsv4_h8=False,
        native_dsv4_h16=False,
        native_glm_h8=False,
        native_dsv41_fp8=False,
        v41_heads_per_block=16,
        hpb=16,
        h_blocks=1,
        h_blocks_full=1,
        rem_heads=0,
        has_extra=False,
        has_attn_sink=False,
        return_lse=False,
        sm_count=48,
        vector_q=True,
        grid_programs=(raw_interleaved,),
        merge_program=object(),
        lse_program=None,
        direct_output=False,
        native_dsv41_h24=True,
        h24_fused_merge=False,
        h24_q_rope=True,
        h24_split_swa=False,
    )
    fake_ws = SimpleNamespace(
        max_chunks_per_row=2,
        tmp_output=torch.empty((rows, 24, 2, 512), dtype=torch.float32),
        tmp_lse=torch.empty((rows, 24, 2), dtype=torch.float32),
        output_buffer=torch.empty((rows, 24, 512), dtype=torch.bfloat16),
        final_lse=torch.empty((rows, 24), dtype=torch.float32),
    )

    # Split [rows, 64] angles must be rejected against a recorded interleaved raw launcher.
    with pytest.raises(ValueError, match="q_angles layout differs from prepared plan"):
        run_unified_decode(
            q_all=q_all,
            swa_k_cache=torch.empty((2, 64 * 528), dtype=torch.uint8),
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            workspace=fake_ws,
            sm_scale=512**-0.5,
            swa_page_size=64,
            q_angles=a_split,
            v41_compute_mode="bf16",
            prepared=prep_launch,
        )

    # Matching interleaved [rows, 32, 2] angles must reach the real launch_h24_decode dispatch.
    class _ReachedDispatch(RuntimeError):
        pass

    seen_prepared: list[object] = []

    def _stop_at_h24_dispatch(*args, **kwargs):
        seen_prepared.append(kwargs.get("_prepared"))
        raise _ReachedDispatch()

    monkeypatch.setattr(h24_decode, "launch_h24_decode", _stop_at_h24_dispatch)
    monkeypatch.setattr(
        "b12x.attention._shared.mla.kernel.launch_h24_decode",
        _stop_at_h24_dispatch,
        raising=False,
    )
    with pytest.raises(_ReachedDispatch):
        run_unified_decode(
            q_all=q_all,
            swa_k_cache=torch.empty((2, 64 * 528), dtype=torch.uint8),
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            workspace=fake_ws,
            sm_scale=512**-0.5,
            swa_page_size=64,
            q_angles=a_interleaved,
            v41_compute_mode="bf16",
            prepared=prep_launch,
        )
    assert seen_prepared == [raw_interleaved]
