"""SM120 Green-Context and cooperative SM contract regressions for DSA indexer."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils.device import (
    effective_cooperative_sms,
    get_active_sm_count,
    get_num_sm,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cap = torch.cuda.get_device_capability(0)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"requires SM120 or SM121, got {cap}")
    return torch.device("cuda", 0)


def _clamp_cooperative_grid(
    grid: tuple[int, int, int], capacity: int
) -> tuple[int, int, int]:
    """Mirror Helios clamp_cooperative_grid: clamp the largest grid axis to fit capacity."""
    axis = 0
    if grid[1] > grid[axis]:
        axis = 1
    if grid[2] > grid[axis]:
        axis = 2
    plane = max(1, grid[(axis + 1) % 3] * grid[(axis + 2) % 3])
    max_workers = max(1, capacity // plane)
    clamped = list(grid)
    clamped[axis] = min(clamped[axis], max_workers)
    return (clamped[0], clamped[1], clamped[2])


def _fp8_golden_topk(q_fp8, weights, k_fp8, k_scales, page_table, seqlens, topk):
    q_f = q_fp8.float()
    k_f = k_fp8.float()
    rows = q_fp8.shape[0]
    page_size = k_fp8.shape[1]
    out_vals = []
    out_idxs = []
    for r in range(rows):
        sl = int(seqlens[r].item())
        npages = (sl + page_size - 1) // page_size
        pids = page_table[r, :npages].long()
        k_seq = k_f[pids].reshape(-1, 128)[:sl]
        ks_seq = k_scales[pids].reshape(-1)[:sl]
        dots = torch.einsum("hd,td->ht", q_f[r], k_seq)
        scores = (torch.relu(dots) * weights[r, :, None]).sum(dim=0) * ks_seq
        k = min(topk, sl)
        vals, idxs = torch.topk(scores, k)
        out_vals.append(vals)
        out_idxs.append(idxs)
    return out_vals, out_idxs


def _assert_fp8_topk_matches(got_idx, got_val, ref_vals, topk, *, atol=2e-2):
    for r, ref_v in enumerate(ref_vals):
        k = ref_v.numel()
        got_v = torch.sort(got_val[r], descending=True).values
        torch.testing.assert_close(got_v[:k], ref_v, atol=atol, rtol=atol)
        if k < topk:
            assert torch.all(got_idx[r, got_val[r] == float("-inf")] == -1)


def _capture_kernel_nodes(fn, stream: torch.cuda.Stream):
    import cuda.bindings.driver as cu

    raw_stream = cu.CUstream(stream.cuda_stream)
    st = cu.cuStreamBeginCapture(
        raw_stream, cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
    )[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        with torch.cuda.stream(stream):
            fn()
    finally:
        st, graph = cu.cuStreamEndCapture(raw_stream)
    assert st == cu.CUresult.CUDA_SUCCESS
    st, _, count = cu.cuGraphGetNodes(graph)
    assert st == cu.CUresult.CUDA_SUCCESS
    st, nodes, _ = cu.cuGraphGetNodes(graph, count)
    assert st == cu.CUresult.CUDA_SUCCESS
    kernel_nodes = []
    for node in nodes:
        st, node_type = cu.cuGraphNodeGetType(node)
        assert st == cu.CUresult.CUDA_SUCCESS
        if node_type == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            kernel_nodes.append(node)
    return graph, kernel_nodes


def _kernel_node_cooperative_flag(node) -> int:
    import cuda.bindings.driver as cu

    st, val = cu.cuGraphKernelNodeGetAttribute(
        node, cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
    )
    assert st == cu.CUresult.CUDA_SUCCESS
    return int(val.cooperative)


def test_dsa_indexer_reserve_sms_validation() -> None:
    from b12x.attention.dsa_indexer._tuning import DsaIndexerQuery, _validate_query
    from b12x.attention.dsa_indexer.api import Caps
    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerPagedScratchCaps,
        B12XIndexerScratchCaps,
        INDEXER_SOURCE_LAYOUT_PAGED,
    )

    for bad in (-1, True, False, "4"):
        with pytest.raises(ValueError, match="reserve_sms"):
            Caps(
                device="cpu",
                num_q_heads=32,
                max_q_rows=4,
                max_page_table_width=64,
                topk=512,
                reserve_sms=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="reserve_sms"):
            B12XIndexerScratchCaps(
                device="cpu",
                source_layout=INDEXER_SOURCE_LAYOUT_PAGED,
                num_q_heads=32,
                max_q_rows=4,
                max_page_table_width=64,
                topk=512,
                reserve_sms=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="reserve_sms"):
            B12XIndexerPagedScratchCaps(
                device="cpu",
                num_q_heads=32,
                max_q_rows=4,
                max_page_table_width=64,
                topk=512,
                reserve_sms=bad,  # type: ignore[arg-type]
            )

    dev = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    base_query = DsaIndexerQuery(
        source_layout="paged",
        mode="decode",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=32,
        num_idx_heads=1,
        max_q_rows=4,
        max_k_rows=4096,
        top_k=512,
        page_size=64,
        score_mode="dsa",
        shared_page_table=False,
        max_page_table_width=64,
        route="auto",
        output_physical_slots=False,
        supertile_k=0,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping({}),
    )
    _validate_query(replace(base_query, reserve_sms=28), dev)
    _validate_query(replace(base_query, active_sm_count=32, reserve_sms=4), dev)
    with pytest.raises(ValueError, match="reserve_sms"):
        _validate_query(replace(base_query, reserve_sms=-1), dev)
    with pytest.raises(ValueError, match="reserve_sms"):
        _validate_query(replace(base_query, reserve_sms=188), dev)
    with pytest.raises(ValueError, match="reserve_sms"):
        _validate_query(replace(base_query, active_sm_count=32, reserve_sms=32), dev)
    for bad_active in (-1, True, False, "32"):
        with pytest.raises(ValueError, match="active_sm_count"):
            _validate_query(
                replace(base_query, active_sm_count=bad_active),  # type: ignore[arg-type]
                dev,
            )
    with pytest.raises(ValueError, match="active_sm_count"):
        _validate_query(replace(base_query, active_sm_count=189), dev)


def test_dsa_indexer_tuning_and_mxfp4_respect_reserve_sms() -> None:
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        resolve_fused_mxfp4_kwargs,
    )
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        FusedMXFP4Config,
        configuration_values,
        default_fused_config,
    )
    from b12x.attention.dsa_indexer._tuning import (
        DsaIndexerConfig,
        DsaIndexerQuery,
        FUSED_MERGE_AUTO,
        FUSED_MERGE_COOPERATIVE,
        TUNING,
        _equivalence,
        _fp8_default_ctas_per_group,
        _validate_config,
    )

    dev = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    fp8_query = DsaIndexerQuery(
        source_layout="paged",
        mode="decode",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=32,
        num_idx_heads=1,
        max_q_rows=4,
        max_k_rows=512 * 64,
        top_k=2048,
        page_size=64,
        score_mode="dsa",
        shared_page_table=False,
        max_page_table_width=512,
        route="auto",
        output_physical_slots=False,
        supertile_k=0,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping({}),
        reserve_sms=0,
    )
    assert _fp8_default_ctas_per_group(fp8_query, dev) == 47
    assert _fp8_default_ctas_per_group(replace(fp8_query, reserve_sms=28), dev) == 40
    assert (
        _equivalence(fp8_query, dev, TUNING.default_config(fp8_query, dev))[
            "fp8_ctas_per_group"
        ]
        == 47
    )
    fp8_reserved = replace(fp8_query, reserve_sms=28)
    assert (
        _equivalence(fp8_reserved, dev, TUNING.default_config(fp8_reserved, dev))[
            "fp8_ctas_per_group"
        ]
        == 40
    )
    assert TUNING.query_schema_version == 26

    mxfp4_query = DsaIndexerQuery(
        source_layout="paged",
        mode="decode",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=32,
        num_idx_heads=1,
        max_q_rows=4,
        max_k_rows=512 * 64,
        top_k=512,
        page_size=64,
        score_mode="dsa",
        shared_page_table=False,
        max_page_table_width=512,
        route="auto",
        output_physical_slots=False,
        supertile_k=0,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        cache_format="mxfp4",
        operands=FrozenMapping(
            {
                "q_mxfp4": {"alignment": 16},
                "q_scales": {"alignment": 16},
                "page_table": {"shape": (4, 512)},
            }
        ),
        reserve_sms=0,
    )
    reserved_query = replace(mxfp4_query, reserve_sms=28)  # 160 effective SMs
    cfg_44 = DsaIndexerConfig(
        backend="native",
        fused_merge=FUSED_MERGE_COOPERATIVE,
        mxfp4=FusedMXFP4Config(ctas_per_row=44, mxfp4_aligned_q=True),
    )
    # 4 * 44 = 176 fits 188 SMs but exceeds 160 effective SMs.
    _validate_config(mxfp4_query, cfg_44, dev)
    with pytest.raises(ValueError, match="resident capacity"):
        _validate_config(reserved_query, cfg_44, dev)

    cfg_auto_44 = replace(cfg_44, fused_merge=FUSED_MERGE_AUTO)
    assert _equivalence(mxfp4_query, dev, cfg_auto_44)["merge"] == "cooperative"
    assert _equivalence(reserved_query, dev, cfg_auto_44)["merge"] == "serial"

    kwargs = resolve_fused_mxfp4_kwargs(
        reserved_query, cfg_auto_44, SimpleNamespace(identity=dev)
    )
    assert kwargs["num_sms"] == 160
    assert kwargs["merge_threshold"] == 512 * 64

    assert default_fused_config(reserved_query, dev).ctas_per_row <= 40
    assert 40 in configuration_values(reserved_query, dev)

    # _multiquery_dense_spec must not double-subtract reserve_sms and must agree
    # with TUNING.default_config under partitioned active_sm_count < device.sm_count.
    mq_query = replace(
        reserved_query,
        max_q_rows=8,
        operands=FrozenMapping(
            {
                "q_mxfp4": {"alignment": 16},
                "q_scales": {"alignment": 16},
                "page_table": {"shape": (2, 512)},
            }
        ),
    )
    mq_cfg = TUNING.default_config(mq_query, dev)
    assert (
        _multiquery_dense_spec(mq_query, mq_cfg, SimpleNamespace(identity=dev))
        is not None
    )

    # Partitioned Green-Context scenario (Blocker #1 regression):
    # max_q_rows=16, width=16384, explicit request page_table (4 requests),
    # physical=188 SMs, active_sm_count=24 SMs (so default_ctas yields rows * ctas > 24
    # serial=True, whereas physical=188 SMs yields serial=False).
    green_mq_query = replace(
        mxfp4_query,
        max_q_rows=16,
        max_page_table_width=256,
        max_k_rows=16384,
        active_sm_count=24,
        operands=FrozenMapping(
            {
                "q_mxfp4": {"alignment": 16},
                "q_scales": {"alignment": 16},
                "page_table": {"shape": (4, 256)},
            }
        ),
    )
    green_mq_cfg = TUNING.default_config(green_mq_query, dev)
    assert green_mq_cfg.mxfp4 is not None
    assert green_mq_cfg.mxfp4.tile_schedule == "contiguous"
    assert green_mq_cfg.mxfp4.mxfp4_serial_state_words == 2
    assert (
        _multiquery_dense_spec(
            green_mq_query, green_mq_cfg, SimpleNamespace(identity=dev)
        )
        is not None
    )
    # _validate_config and resolve_fused_mxfp4_kwargs agree on cooperative rejection
    # when 32 < rows * ctas <= 188.
    green_coop_cfg = DsaIndexerConfig(
        backend="native",
        fused_merge=FUSED_MERGE_COOPERATIVE,
        mxfp4=FusedMXFP4Config(ctas_per_row=4, mxfp4_aligned_q=True),
    )
    with pytest.raises(ValueError, match="resident capacity"):
        _validate_config(green_mq_query, green_coop_cfg, dev)
    with pytest.raises(ValueError, match="resident capacity"):
        resolve_fused_mxfp4_kwargs(
            green_mq_query, green_coop_cfg, SimpleNamespace(identity=dev)
        )


def test_dsa_indexer_sm_helpers_route_through_effective_cooperative_sms(
    monkeypatch,
) -> None:
    from b12x.attention.dsa_indexer import _impl, fused_indexer, kernel, scratch

    active_sms = {"value": 160}

    def fake_effective(dev, reserve_sms=0, stream=None, *, available_sms=None):
        base = active_sms["value"] if available_sms is None else available_sms
        return effective_cooperative_sms(None, reserve_sms, available_sms=base)

    monkeypatch.setattr(fused_indexer, "effective_cooperative_sms", fake_effective)
    monkeypatch.setattr(scratch, "effective_cooperative_sms", fake_effective)
    monkeypatch.setattr(kernel, "effective_cooperative_sms", fake_effective)
    monkeypatch.setattr(_impl, "effective_cooperative_sms", fake_effective)

    dev = torch.device("cuda", 0)
    assert (
        fused_indexer._resolve_default_ctas_per_group(
            num_rows=4, max_pages=1024, device=dev, reserve_sms=0
        )
        == 40
    )
    assert (
        fused_indexer._resolve_default_ctas_per_group(
            num_rows=4, max_pages=1024, device=dev, reserve_sms=20
        )
        == 35
    )
    launch_cfg = fused_indexer._resolve_fused_launch_config(
        num_rows=32, width=4096, device=dev, reserve_sms=20
    )
    assert launch_cfg.total_ctas <= 140
    ws_full = fused_indexer.fused_indexer_workspace_nbytes(
        64, 4096, 512, device=dev, reserve_sms=0
    )
    ws_reserved = fused_indexer.fused_indexer_workspace_nbytes(
        64, 4096, 512, device=dev, reserve_sms=120
    )
    assert ws_reserved < ws_full

    # Uncached persistent/stream CTA queries reflect live SM partition changes.
    assert kernel._default_dsa_persistent_ctas(0) == 160 * 4
    active_sms["value"] = 80
    assert kernel._default_dsa_persistent_ctas(0) == 80 * 4
    assert kernel._resolve_stream_scorer_ctas(device_index=0, q_rows=4) == 20

    plan = scratch.plan_indexer_scratch(
        scratch.B12XIndexerScratchCaps(
            device=dev,
            source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=32,
            max_q_rows=4,
            max_page_table_width=512,
            topk=2048,
            route=scratch.INDEXER_PAGED_ROUTE_FUSED,
            reserve_sms=16,
        )
    )
    assert plan.layout.reserve_sms == 16
    assert plan.layout.fused_ctas_per_group == 16  # (80 - 16) // 4


def test_run_fused_paged_indexer_forces_serial_fallback_when_grid_exceeds_effective_sms(
    monkeypatch,
) -> None:
    from b12x.attention.dsa_indexer import fused_indexer

    captured = []
    monkeypatch.setattr(
        fused_indexer,
        "effective_cooperative_sms",
        lambda _dev, reserve_sms=0, *, available_sms=None: (
            (16 if available_sms is None else available_sms) - reserve_sms
        ),
    )
    monkeypatch.setattr(fused_indexer, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        fused_indexer,
        "_launch_fused",
        lambda k, *a, **kw: captured.append(k),
    )

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device tensors")
    dev = torch.device("cuda", 0)
    rows, heads, topk, pages = 4, 32, 512, 64
    # 4 * 8 = 32 CTAs > 16 effective SMs (even though ctas_per_group=8 <= 16).
    fused_indexer.run_fused_paged_indexer(
        q_bytes=torch.empty((rows, heads, 128), dtype=torch.uint8, device=dev),
        weights=torch.empty((rows, heads), dtype=torch.float32, device=dev),
        k_quant_bytes=torch.empty((pages, 64, 128), dtype=torch.uint8, device=dev),
        k_scales=torch.empty((pages, 64), dtype=torch.float32, device=dev),
        real_page_table=torch.zeros((rows, pages), dtype=torch.int32, device=dev),
        seqlens=torch.full((rows,), pages * 64, dtype=torch.int32, device=dev),
        num_heads=heads,
        topk=topk,
        ctas_per_group=8,
        merge_threshold=0,
    )
    assert len(captured) == 1
    assert captured[0].merge_threshold == fused_indexer._FORCE_LAST_CTA
    assert captured[0].coop_merge_possible is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_fused_indexer_sets_cuda_cooperative_launch_attribute() -> None:
    """Cooperative DSAFusedIndexerKernel launches must set CU_LAUNCH_ATTRIBUTE_COOPERATIVE."""
    import cuda.bindings.driver as cu
    from b12x.attention.dsa_indexer import fused_indexer, mxfp4
    from tests.experimental.b12x.attention import test_fused_mxfp4 as tf

    device = _require_sm12x()
    rows, heads, topk, pages = 4, 32, 512, 64
    q_fp8 = (torch.randn((rows, heads, 128), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((rows, heads), dtype=torch.float32, device=device)
    k_fp8 = (torch.randn((pages, 64, 128), device=device) * 0.5).to(torch.float8_e4m3fn)
    k_scales = torch.rand((pages, 64), dtype=torch.float32, device=device) + 0.1
    pt = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    seqlens = torch.full((rows,), pages * 64, dtype=torch.int32, device=device)
    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_v = torch.empty((rows, topk), dtype=torch.float32, device=device)
    pack_cap, state_cap = fused_indexer.fused_indexer_scratch_capacity(rows, topk, 32)
    pack_v = torch.empty(pack_cap, dtype=torch.float32, device=device)
    pack_i = torch.empty(pack_cap, dtype=torch.int32, device=device)
    state = torch.zeros(state_cap, dtype=torch.int32, device=device)

    def _run_fp8(threshold: int):
        fused_indexer.run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=weights,
            k_quant_bytes=k_fp8.view(torch.uint8),
            k_scales=k_scales,
            real_page_table=pt,
            seqlens=seqlens,
            num_heads=heads,
            topk=topk,
            ctas_per_group=8,
            merge_threshold=threshold,
            out_indices=out_i,
            out_values=out_v,
            pack_values=pack_v,
            pack_indices=pack_i,
            merge_state=state,
            merge_state_preinitialized=True,
        )

    # Warm up both cooperative and serial variants before graph capture.
    _run_fp8(0)
    _run_fp8(fused_indexer._FORCE_LAST_CTA)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    graph_coop, nodes_coop = _capture_kernel_nodes(lambda: _run_fp8(0), stream)
    try:
        assert len(nodes_coop) == 1
        assert _kernel_node_cooperative_flag(nodes_coop[0]) == 1
    finally:
        cu.cuGraphDestroy(graph_coop)

    graph_serial, nodes_serial = _capture_kernel_nodes(
        lambda: _run_fp8(fused_indexer._FORCE_LAST_CTA), stream
    )
    try:
        assert len(nodes_serial) == 1
        assert _kernel_node_cooperative_flag(nodes_serial[0]) == 0
    finally:
        cu.cuGraphDestroy(graph_serial)

    # Verify MXFP4 cooperative kernel node carries CU_LAUNCH_ATTRIBUTE_COOPERATIVE=1
    # (exactly 1 cooperative node, while state reset remains non-cooperative) and
    # serial MXFP4 carries 0 cooperative nodes.
    case = tf._case(page_size=64, gathered=False, shared=False, width=4096)
    case.args["ctas_per_row"] = 8
    case.mutate(0, case.width, "mixed")
    call = mxfp4.prepare_fused_mxfp4(**case.args)
    torch.cuda.synchronize(device)
    graph_mxfp4, nodes_mxfp4 = _capture_kernel_nodes(call, stream)
    try:
        coop_flags = [_kernel_node_cooperative_flag(n) for n in nodes_mxfp4]
        assert coop_flags.count(1) == 1, (
            f"expected exactly 1 cooperative MXFP4 node, got {coop_flags}"
        )
    finally:
        cu.cuGraphDestroy(graph_mxfp4)

    case_serial = tf._case(page_size=64, gathered=False, shared=False, width=4096)
    case_serial.args["ctas_per_row"] = 8
    case_serial.args["reserve_sms"] = get_num_sm(device) - 8
    case_serial.mutate(1, case_serial.width, "mixed")
    call_serial = mxfp4.prepare_fused_mxfp4(**case_serial.args)
    torch.cuda.synchronize(device)
    graph_mxfp4_serial, nodes_mxfp4_serial = _capture_kernel_nodes(call_serial, stream)
    try:
        serial_flags = [_kernel_node_cooperative_flag(n) for n in nodes_mxfp4_serial]
        assert len(serial_flags) >= 1 and serial_flags.count(1) == 0, (
            f"expected 0 cooperative MXFP4 serial nodes, got {serial_flags}"
        )
    finally:
        cu.cuGraphDestroy(graph_mxfp4_serial)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_fp8_and_mxfp4_fused_indexer_green_context_no_deadlock() -> None:
    """FP8 and MXFP4 fused indexer execute cleanly inside a partitioned Green Context."""
    import cuda.bindings.driver as cu
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x.attention.dsa_indexer import fused_indexer, mxfp4
    from tests.experimental.b12x.attention import test_fused_mxfp4 as tf

    device = _require_sm12x()
    total_sms = get_num_sm(device)
    if total_sms < 64:
        pytest.skip(
            f"requires >= 64 SMs to partition a 32-SM Green Context, got {total_sms}"
        )
    streams, resources = split_device_green_ctx_by_sm_count(device, [32])
    small_stream = streams[0]
    small_sms = int(resources[0].sm.smCount)
    assert 8 <= small_sms < total_sms

    st, gctx = cu.cuStreamGetGreenCtx(cu.CUstream(small_stream.cuda_stream))
    assert st == cu.CUresult.CUDA_SUCCESS
    st, green_cu_ctx = cu.cuCtxFromGreenCtx(gctx)
    assert st == cu.CUresult.CUDA_SUCCESS

    rows, heads, topk, pages = 4, 32, 512, 128
    torch.manual_seed(20261206)
    q_fp8 = (torch.randn((rows, heads, 128), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((rows, heads), dtype=torch.float32, device=device)
    k_fp8 = (torch.randn((pages, 64, 128), device=device) * 0.5).to(torch.float8_e4m3fn)
    k_scales = torch.rand((pages, 64), dtype=torch.float32, device=device) + 0.1
    pt = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    seqlens = torch.tensor(
        [pages * 64, pages * 64 - 19, pages * 64 - 131, 777],
        dtype=torch.int32,
        device=device,
    )
    ref_vals, _ = _fp8_golden_topk(q_fp8, weights, k_fp8, k_scales, pt, seqlens, topk)

    # Pre-allocate MXFP4 buffers on primary context before pushing Green Context.
    case_auto = tf._case(page_size=64, gathered=False, shared=False, width=4096)
    case_auto.args["ctas_per_row"] = None
    expected_auto, logical_auto = case_auto.mutate(0, case_auto.width, "mixed")

    case_over = tf._case(page_size=64, gathered=False, shared=False, width=4096)
    case_over.args["ctas_per_row"] = (
        small_sms // 2
    )  # rows * ctas = 2 * small_sms > small_sms
    expected_over, logical_over = case_over.mutate(1, case_over.width, "mixed")
    torch.cuda.synchronize(device)

    st = cu.cuCtxPushCurrent(green_cu_ctx)[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        with torch.cuda.stream(small_stream):
            assert get_active_sm_count(0) == small_sms
            assert effective_cooperative_sms(device, 0) == small_sms

            # 1. FP8 default cooperative path sized to small_sms.
            idx_auto, val_auto = fused_indexer.run_fused_paged_indexer(
                q_bytes=q_fp8.view(torch.uint8),
                weights=weights,
                k_quant_bytes=k_fp8.view(torch.uint8),
                k_scales=k_scales,
                real_page_table=pt,
                seqlens=seqlens,
                num_heads=heads,
                topk=topk,
            )
            small_stream.synchronize()
            _assert_fp8_topk_matches(idx_auto, val_auto, ref_vals, topk)

            # 2. FP8 oversized explicit ctas_per_group -> automatic serial fallback.
            idx_over, val_over = fused_indexer.run_fused_paged_indexer(
                q_bytes=q_fp8.view(torch.uint8),
                weights=weights,
                k_quant_bytes=k_fp8.view(torch.uint8),
                k_scales=k_scales,
                real_page_table=pt,
                seqlens=seqlens,
                num_heads=heads,
                topk=topk,
                ctas_per_group=small_sms // 2,
                merge_threshold=0,
            )
            small_stream.synchronize()
            _assert_fp8_topk_matches(idx_over, val_over, ref_vals, topk)

            # 3. MXFP4 default cooperative path sized to small_sms.
            call_auto = mxfp4.prepare_fused_mxfp4(**case_auto.args)
            call_auto()
            small_stream.synchronize()
            tf._assert_selected(case_auto, expected_auto, logical_auto)

            # 4. MXFP4 oversized explicit ctas_per_row -> automatic serial fallback.
            call_over = mxfp4.prepare_fused_mxfp4(**case_over.args)
            call_over()
            small_stream.synchronize()
            tf._assert_selected(case_over, expected_over, logical_over)
    finally:
        cu.cuCtxPopCurrent()

    assert get_active_sm_count(0) == total_sms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "grid_layout,tile_schedule,rows,ctas_per_row",
    [
        ("flat", "contiguous", 4, None),
        ("row_major", "contiguous", 4, None),
        ("row_major", "cyclic", 4, None),
        ("slice_major", "contiguous", 4, None),
        ("slice_major", "cyclic", 4, None),
        # Row-axis clamping: rows > ctas_per_row so Helios clamps the row dimension.
        ("row_major", "cyclic", 16, 11),
        ("slice_major", "contiguous", 16, 11),
    ],
)
def test_sm120_mxfp4_survives_helios_cooperative_grid_clamping_in_green_ctx(
    monkeypatch,
    grid_layout: str,
    tile_schedule: str,
    rows: int,
    ctas_per_row: int | None,
) -> None:
    """Compile full-device cooperative MXFP4 graph, clamp grid per Helios, replay in Green Context."""
    import cuda.bindings.driver as cu
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x.attention.dsa_indexer import fused_indexer, mxfp4
    from tests.experimental.b12x.attention import test_fused_mxfp4 as tf

    device = _require_sm12x()
    full_sms = get_num_sm(device)
    if full_sms < 160:
        pytest.skip(
            f"requires >= 160 SMs to test 156-SM cooperative clamping, got {full_sms}"
        )

    streams, resources = split_device_green_ctx_by_sm_count(device, [32])
    compute_stream = streams[1]
    compute_sms = int(resources[1].sm.smCount)
    assert compute_sms < full_sms

    ctas = (full_sms // rows) if ctas_per_row is None else ctas_per_row
    assert rows * ctas <= full_sms
    assert rows * ctas > compute_sms

    constructor = fused_indexer.DSAFusedIndexerKernel

    def configured_kernel(**kwargs):
        kwargs.update(grid_layout=grid_layout, tile_schedule=tile_schedule)
        return constructor(**kwargs)

    monkeypatch.setattr(fused_indexer, "DSAFusedIndexerKernel", configured_kernel)

    # Build a multi-row MXFP4 case with enough 512-key tiles for all CTAs.
    width = max(4096, ((ctas * 512 + 4095) // 4096) * 4096)
    page_size = 64
    pages = width // page_size
    page_bytes = page_size * 68
    pool = torch.empty((pages, page_bytes), dtype=torch.uint8, device=device)
    gen = torch.Generator().manual_seed(20261206)
    keys = torch.randint(0, 256, (width, 64), dtype=torch.uint8, generator=gen)
    scales = (
        torch.tensor([127, 128, 129, 130], dtype=torch.uint8).expand(width, 4).clone()
    )
    pool[:, : page_size * 64].copy_(keys.reshape(pages, page_size * 64))
    pool[:, page_size * 64 :].copy_(scales.reshape(pages, page_size * 4))

    args = dict(
        q_mxfp4=torch.empty((rows, 32, 64), dtype=torch.uint8, device=device),
        q_scales=torch.empty((rows, 32, 4), dtype=torch.uint8, device=device),
        query_weights=torch.empty((rows, 32), dtype=torch.bfloat16, device=device),
        index_k_cache=pool,
        page_table=torch.empty((rows, pages), dtype=torch.int32, device=device),
        cache_lengths=torch.empty((rows,), dtype=torch.int32, device=device),
        active_width=torch.empty((1,), dtype=torch.int32, device=device),
        output_indices=torch.empty((rows, 512), dtype=torch.int32, device=device),
        output_scores=torch.empty((rows, 512), dtype=torch.float32, device=device),
        page_size=page_size,
        ctas_per_row=ctas,
    )
    case = tf._Case(args, page_size, width, 0, keys, scales)
    expected, logical = case.mutate(0, width, "mixed")

    call = mxfp4.prepare_fused_mxfp4(**args)
    torch.cuda.synchronize(device)
    tf._assert_selected(case, expected, logical)
    ref_indices = args["output_indices"].clone()
    ref_scores = args["output_scores"].clone()

    # Capture on full-SM primary context, then clamp cooperative node grids per Helios.
    cap_stream = torch.cuda.Stream(device=device)
    graph, kernel_nodes = _capture_kernel_nodes(call, cap_stream)
    graph_exec = None
    try:
        clamped_any = False
        for node in kernel_nodes:
            if _kernel_node_cooperative_flag(node) != 1:
                continue
            st, params = cu.cuGraphKernelNodeGetParams(node)
            assert st == cu.CUresult.CUDA_SUCCESS
            orig_grid = (
                int(params.gridDimX),
                int(params.gridDimY),
                int(params.gridDimZ),
            )
            # Also exercise a non-divisible flat clamp (compute_sms - 2).
            target_cap = compute_sms - 2 if grid_layout == "flat" else compute_sms
            new_grid = _clamp_cooperative_grid(orig_grid, target_cap)
            assert new_grid != orig_grid
            assert new_grid[0] * new_grid[1] * new_grid[2] <= compute_sms
            params.gridDimX, params.gridDimY, params.gridDimZ = new_grid
            st = cu.cuGraphKernelNodeSetParams(node, params)[0]
            assert st == cu.CUresult.CUDA_SUCCESS
            clamped_any = True
        assert clamped_any, "expected a cooperative MXFP4 kernel node to clamp"

        st, graph_exec = cu.cuGraphInstantiate(graph, 0)
        assert st == cu.CUresult.CUDA_SUCCESS

        # Replay 3 times inside the partitioned Green Context stream.
        raw_green = cu.CUstream(compute_stream.cuda_stream)
        for _ in range(3):
            args["output_indices"].fill_(-17)
            args["output_scores"].fill_(float("nan"))
            torch.cuda.synchronize(device)
            st = cu.cuGraphLaunch(graph_exec, raw_green)[0]
            assert st == cu.CUresult.CUDA_SUCCESS
            compute_stream.synchronize()
            assert not bool(call.scratch[-1].count_nonzero())
            tf._assert_selected(case, expected, logical)
            assert torch.equal(
                torch.sort(args["output_scores"], dim=1).values,
                torch.sort(ref_scores, dim=1).values,
            )
    finally:
        if graph_exec is not None:
            cu.cuGraphExecDestroy(graph_exec)
        cu.cuGraphDestroy(graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,clamp_delta", [(4, 0), (4, 2), (8, 3)])
def test_sm120_fp8_survives_helios_cooperative_grid_clamping_in_green_ctx(
    rows: int, clamp_delta: int
) -> None:
    """Compile full-device cooperative FP8 graph, clamp grid per Helios, replay in Green Context."""
    import cuda.bindings.driver as cu
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x.attention.dsa_indexer import fused_indexer

    device = _require_sm12x()
    full_sms = get_num_sm(device)
    if full_sms < 160:
        pytest.skip(
            f"requires >= 160 SMs to test 156-SM cooperative clamping, got {full_sms}"
        )

    streams, resources = split_device_green_ctx_by_sm_count(device, [32])
    compute_stream = streams[1]
    compute_sms = int(resources[1].sm.smCount)
    assert compute_sms < full_sms

    ctas = full_sms // rows
    assert rows * ctas > compute_sms
    heads, topk, pages = 32, 512, max(128, ctas * 2)

    torch.manual_seed(20261206 + rows)
    q_fp8 = (torch.randn((rows, heads, 128), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((rows, heads), dtype=torch.float32, device=device)
    k_fp8 = (torch.randn((pages, 64, 128), device=device) * 0.5).to(torch.float8_e4m3fn)
    k_scales = torch.rand((pages, 64), dtype=torch.float32, device=device) + 0.1
    pt = (
        torch.arange(pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    seqlens = torch.tensor(
        [pages * 64 - r * 73 for r in range(rows)], dtype=torch.int32, device=device
    )
    ref_vals, _ = _fp8_golden_topk(q_fp8, weights, k_fp8, k_scales, pt, seqlens, topk)

    out_i = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_v = torch.empty((rows, topk), dtype=torch.float32, device=device)
    pack_cap, state_cap = fused_indexer.fused_indexer_scratch_capacity(
        rows, topk, full_sms
    )
    pack_v = torch.empty(pack_cap, dtype=torch.float32, device=device)
    pack_i = torch.empty(pack_cap, dtype=torch.int32, device=device)
    state = torch.zeros(state_cap, dtype=torch.int32, device=device)

    def _run():
        fused_indexer.run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=weights,
            k_quant_bytes=k_fp8.view(torch.uint8),
            k_scales=k_scales,
            real_page_table=pt,
            seqlens=seqlens,
            num_heads=heads,
            topk=topk,
            ctas_per_group=ctas,
            merge_threshold=0,
            out_indices=out_i,
            out_values=out_v,
            pack_values=pack_v,
            pack_indices=pack_i,
            merge_state=state,
            merge_state_preinitialized=True,
        )

    _run()
    torch.cuda.synchronize(device)
    _assert_fp8_topk_matches(out_i, out_v, ref_vals, topk)

    cap_stream = torch.cuda.Stream(device=device)
    graph, kernel_nodes = _capture_kernel_nodes(_run, cap_stream)
    graph_exec = None
    try:
        assert len(kernel_nodes) == 1
        node = kernel_nodes[0]
        assert _kernel_node_cooperative_flag(node) == 1
        st, params = cu.cuGraphKernelNodeGetParams(node)
        assert st == cu.CUresult.CUDA_SUCCESS
        orig_grid = (int(params.gridDimX), int(params.gridDimY), int(params.gridDimZ))
        new_grid = _clamp_cooperative_grid(orig_grid, compute_sms - clamp_delta)
        assert new_grid[0] < orig_grid[0]
        params.gridDimX, params.gridDimY, params.gridDimZ = new_grid
        st = cu.cuGraphKernelNodeSetParams(node, params)[0]
        assert st == cu.CUresult.CUDA_SUCCESS

        st, graph_exec = cu.cuGraphInstantiate(graph, 0)
        assert st == cu.CUresult.CUDA_SUCCESS

        raw_green = cu.CUstream(compute_stream.cuda_stream)
        for _ in range(3):
            out_i.fill_(-17)
            out_v.fill_(float("nan"))
            torch.cuda.synchronize(device)
            st = cu.cuGraphLaunch(graph_exec, raw_green)[0]
            assert st == cu.CUresult.CUDA_SUCCESS
            compute_stream.synchronize()
            assert not bool(state.count_nonzero())
            _assert_fp8_topk_matches(out_i, out_v, ref_vals, topk)
    finally:
        if graph_exec is not None:
            cu.cuGraphExecDestroy(graph_exec)
        cu.cuGraphDestroy(graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm12x_mxfp4_preparation_session_green_context_and_cache_isolation() -> None:
    """PreparationSession + CompilePool + MXFP4PreparedState stay consistent inside
    a partitioned Green Context and isolate @program_cache entries across SM partitions
    on the same GPU ordinal."""
    import cuda.bindings.driver as cu
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.attention import dsa_indexer as api
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        MXFP4PreparedState,
        compile_fused_mxfp4,
    )
    from b12x.attention.dsa_indexer._mxfp4_tuning import FusedMXFP4Config
    from b12x.attention.dsa_indexer._tuning import (
        DsaIndexerConfig,
        FUSED_MERGE_COOPERATIVE,
        TUNING,
    )
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared
    from b12x.preparation.device import detect_device
    from tests.experimental.b12x.attention import test_mxfp4_multiquery as mq

    device = _require_sm12x()
    total_sms = get_num_sm(device)
    if total_sms < 64:
        pytest.skip(
            f"requires >= 64 SMs to partition a 32-SM Green Context, got {total_sms}"
        )

    streams, resources = split_device_green_ctx_by_sm_count(device, [32])
    small_stream = streams[0]
    small_sms = int(resources[0].sm.smCount)
    assert 8 <= small_sms < total_sms

    st, gctx = cu.cuStreamGetGreenCtx(cu.CUstream(small_stream.cuda_stream))
    assert st == cu.CUresult.CUDA_SUCCESS
    st, green_cu_ctx = cu.cuCtxFromGreenCtx(gctx)
    assert st == cu.CUresult.CUDA_SUCCESS

    rows = 16
    batch = 4
    heads = 32
    page_size = 64
    page_width = 256  # width = 16384
    width = page_width * page_size
    pool_pages = 64

    q_mxfp4, q_scales, query_weights, pool = mq._make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=pool_pages,
        seed=20261207,
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(20261208)
    page_table = torch.randint(
        0,
        pool_pages,
        (batch, page_width),
        dtype=torch.int32,
        device=device,
        generator=gen,
    )
    request_ids = (
        torch.arange(batch, dtype=torch.int32, device=device)
        .repeat_interleave(rows // batch)
        .contiguous()
    )
    cache_lengths = torch.randint(
        4096, width + 1, (rows,), dtype=torch.int32, device=device, generator=gen
    )
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    out_i = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_v = torch.empty((rows, 512), dtype=torch.float32, device=device)
    args = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i,
        output_scores=out_v,
    )
    caps = api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
    )
    invocation = api.invocation_from_tensors(caps, **args)
    ref_scores = mq._reference_scores(
        q_mxfp4,
        q_scales,
        query_weights,
        pool,
        page_table,
        cache_lengths,
        width,
        page_size,
        width=width,
        row_to_req=request_ids,
    )
    torch.cuda.synchronize(device)

    # 1. Explicit-request multi-query MXFP4 prepared via PreparationSession (using
    # offline CompilePool workers) inside a 32-SM Green Context.
    st = cu.cuCtxPushCurrent(green_cu_ctx)[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        with torch.cuda.stream(small_stream):
            green_plan = api.plan(caps, invocation=invocation)
            assert green_plan.query.active_sm_count == small_sms

            # Cooperative override that fits total_sms but exceeds small_sms must be
            # rejected consistently by TUNING validation.
            oversized_coop = DsaIndexerConfig(
                backend="native",
                fused_merge=FUSED_MERGE_COOPERATIVE,
                mxfp4=FusedMXFP4Config(
                    ctas_per_row=(small_sms // rows) + 2, mxfp4_aligned_q=True
                ),
            )
            assert rows * oversized_coop.mxfp4.ctas_per_row <= total_sms
            assert rows * oversized_coop.mxfp4.ctas_per_row > small_sms
            with pytest.raises(ValueError, match="resident capacity"):
                TUNING.validate_config(
                    green_plan.query, oversized_coop, detect_device(device).identity
                )

            with PreparationSession(device=device, autotune=False) as session:

                def _prepare_call(state):
                    specs = state.layout.scratch_specs()
                    scratch = [
                        torch.empty(s.shape, dtype=s.dtype, device=device)
                        for s in specs
                    ]
                    binding = api.bind(
                        green_plan,
                        scratch=scratch,
                        request_ids=request_ids,
                        **args,
                    )
                    return PreparedCall(
                        run=lambda: api.run(binding),
                        output=out_i,
                        owners=(scratch, binding),
                    )

                session.prepare(
                    (green_plan.request(name="green_mq", prepare_call=_prepare_call),)
                )
                state = require_prepared(green_plan, "attention.dsa_indexer", device)
                assert state.multiquery_dense is not None
                assert state.programs.facts["effective_sms"] == small_sms

                scratch = [
                    torch.empty(s.shape, dtype=s.dtype, device=device)
                    for s in api.scratch_specs(green_plan, device=device)
                ]
                binding = api.bind(
                    green_plan, scratch=scratch, request_ids=request_ids, **args
                )
                api.run(binding)
                small_stream.synchronize()
                mq._assert_topk512_exact(out_i, out_v, ref_scores)
    finally:
        cu.cuCtxPopCurrent()

    # 2. Cross-partition @program_cache(scope="preparation") isolation on ordinal 0:
    # compiling inside a single PreparationProgramCache for both the 32-SM Green
    # Context query and the full-SM primary context query produces distinct cached
    # programs with matching effective_sms and non-None executables.
    full_plan = api.plan(caps, invocation=invocation)
    assert full_plan.query.active_sm_count == 0
    detected = detect_device(device)
    green_cfg = TUNING.default_config(green_plan.query, detected.identity)
    full_cfg = TUNING.default_config(full_plan.query, detected.identity)
    with PreparationProgramCache().activate():
        progs_green = compile_fused_mxfp4(
            TUNING.encode_query(replace(green_plan.query, autotune_effort="default")),
            TUNING.encode_config(green_cfg),
            0,
        )
        progs_full = compile_fused_mxfp4(
            TUNING.encode_query(replace(full_plan.query, autotune_effort="default")),
            TUNING.encode_config(full_cfg),
            0,
        )
    assert progs_green is not progs_full
    assert progs_green.facts["effective_sms"] == small_sms
    assert progs_full.facts["effective_sms"] == total_sms
    assert progs_green.local is not None
    assert progs_full.local is not None

    # MXFP4PreparedState rejects mismatched compiled effective_sms vs query SM budget.
    with pytest.raises(ValueError, match="effective SM budget"):
        MXFP4PreparedState(caps, green_plan.query, green_cfg, detected, progs_full)


def test_fp8_paged_fused_succeeds_when_effective_sms_below_max_q_rows(
    monkeypatch,
) -> None:
    """FP8 paged_fused with effective_cooperative_sms < max_q_rows (e.g. 8-SM Green
    Context or high reserve_sms) clamps ctas_per_group=1 and must not fail pack
    scratch validation during compile_indexer or live index_topk_fp8, and eager
    prepared replay must skip driver SM queries."""
    device = _require_sm12x()
    total_sms = get_num_sm(device)
    if total_sms < 16:
        pytest.skip(f"Requires >= 16 SMs to test num_sms < max_q_rows, got {total_sms}")

    from b12x._lib.compile_plan import load_programs
    from b12x.attention.dsa_indexer import (
        _preparation,
        api,
        fused_indexer,
        paged as dsa_paged,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerScratchCaps,
        plan_indexer_scratch,
    )
    from b12x.preparation.device import detect_device

    is_sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    rows = 6 if is_sm121 else 16
    heads = 64
    topk = 512
    page_size = 64
    max_pages = 16
    small_sms = 4 if is_sm121 else 8

    # Both explicit active_sm_count=small_sms and reserve_sms=total_sms-small_sms yield num_sms < rows.
    for caps_kwargs in (
        {"active_sm_count": small_sms, "reserve_sms": 0},
        {"active_sm_count": 0, "reserve_sms": total_sms - small_sms},
    ):
        plan = plan_indexer_scratch(
            B12XIndexerScratchCaps(
                device=device,
                source_layout="paged",
                num_q_heads=heads,
                max_q_rows=rows,
                max_page_table_width=max_pages,
                topk=topk,
                page_size=page_size,
                mode="decode",
                route="auto",
                **caps_kwargs,
            )
        )
        assert plan.inner.layout.route == "paged_fused"
        assert plan.inner.layout.fused_ctas_per_group == 1
        assert plan.inner.layout.fused_pack_elements == small_sms * topk
        assert plan.inner.layout.fused_pack_elements < rows * topk

    # Live GPU execution through plan_indexer_scratch -> bind -> index_topk_fp8.
    torch.manual_seed(202607)
    num_cache_pages = max_pages + 4
    q_fp8 = torch.randn((rows, heads, 128), device=device, dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((rows, heads), device=device, dtype=torch.float32)
    index_k_cache = torch.empty(
        (num_cache_pages, page_size * (128 + 4)), device=device, dtype=torch.uint8
    )
    quant_view, scale_view = dsa_paged._split_index_k_cache_runtime_views(index_k_cache)
    quant_view.copy_(
        torch.randn(quant_view.shape, device=device, dtype=torch.float32)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    scale_view.copy_(torch.rand(scale_view.shape, device=device, dtype=torch.float32))
    real_page_table = (
        torch.arange(max_pages, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, max_pages)
        .contiguous()
    )
    seqlens = torch.full(
        (rows,), max_pages * page_size, device=device, dtype=torch.int32
    )
    active_width = torch.tensor([max_pages], device=device, dtype=torch.int32)
    out_indices = torch.empty((rows, topk), device=device, dtype=torch.int32)
    out_scores = torch.empty((rows, topk), device=device, dtype=torch.float32)

    plan_small = plan_indexer_scratch(
        B12XIndexerScratchCaps(
            device=device,
            source_layout="paged",
            num_q_heads=heads,
            max_q_rows=rows,
            max_page_table_width=max_pages,
            topk=topk,
            page_size=page_size,
            mode="decode",
            route="auto",
            active_sm_count=small_sms,
        )
    )
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_small.scratch_specs()
    ]
    binding = plan_small.bind(
        scratch=scratch,
        real_page_table=real_page_table,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=heads,
    )

    # Also verify compile_indexer succeeds with effective SMs = small_sms < max_q_rows.
    caps_api = api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        page_size=page_size,
        mode="decode",
        route="auto",
        reserve_sms=total_sms - small_sms,
    )
    invocation = _preparation.invocation_from_tensors(
        caps_api,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=index_k_cache,
        page_table=real_page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_indices,
        output_scores=out_scores,
    )
    query = _preparation._query(caps_api, invocation)
    cfg = TUNING.default_config(query, detect_device(device).identity)
    compiled_programs = _preparation.compile_indexer(
        TUNING.encode_query(query), TUNING.encode_config(cfg), 0
    )
    assert "fused" in compiled_programs

    # Live eager execution through index_topk_fp8 with workspace scratch sized for small_sms SMs.
    idx_small = dsa_paged.index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=index_k_cache,
        binding=binding,
        page_size=page_size,
        topk=topk,
        expected_num_q_heads=heads,
        out_indices=out_indices,
        out_scores=out_scores,
    )
    ref_idx, _ = fused_indexer.run_fused_paged_indexer(
        q_bytes=q_fp8.view(torch.uint8),
        weights=weights,
        k_quant_bytes=quant_view,
        k_scales=scale_view,
        real_page_table=real_page_table,
        seqlens=seqlens,
        num_heads=heads,
        topk=topk,
        ctas_per_group=1,
        merge_threshold=fused_indexer._FORCE_LAST_CTA,
    )
    torch.cuda.synchronize(device)
    for r in range(rows):
        assert set(idx_small[r].cpu().tolist()) == set(ref_idx[r].cpu().tolist())

    # Prepared FP8 replay (explicit launcher + ctas_per_group + merge_threshold)
    # must not invoke effective_cooperative_sms on eager replay.
    loaded_launchers = load_programs(compiled_programs)

    def _forbid_sm_query(*_args, **_kwargs):
        raise AssertionError(
            "prepared FP8 replay must not query effective_cooperative_sms"
        )

    monkeypatch.setattr(fused_indexer, "effective_cooperative_sms", _forbid_sm_query)
    out_replay = torch.empty_like(out_indices)
    out_replay_scores = torch.empty_like(out_scores)
    dsa_paged.index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=index_k_cache,
        binding=binding,
        page_size=page_size,
        topk=topk,
        expected_num_q_heads=heads,
        out_indices=out_replay,
        out_scores=out_replay_scores,
        launchers=loaded_launchers,
    )
    torch.cuda.synchronize(device)
    for r in range(rows):
        assert set(out_replay[r].cpu().tolist()) == set(ref_idx[r].cpu().tolist())


def test_plan_indexer_scratch_mxfp4_preserves_active_sm_count() -> None:
    """Direct plan_indexer_scratch(..., cache_format='mxfp4') must apply and
    validate caps.active_sm_count rather than dropping it for physical SM count."""
    device = _require_sm12x()
    total_sms = get_num_sm(device)
    if total_sms <= 32:
        pytest.skip(
            f"Requires > 32 SMs to distinguish active_sm_count=24, got {total_sms}"
        )

    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerScratchCaps,
        plan_indexer_scratch,
    )

    common = dict(
        device=device,
        source_layout="paged",
        num_q_heads=64,
        max_q_rows=4,
        max_page_table_width=512,
        topk=512,
        page_size=64,
        mode="decode",
        cache_format="mxfp4",
    )
    plan_full = plan_indexer_scratch(B12XIndexerScratchCaps(**common))
    plan_active_24 = plan_indexer_scratch(
        B12XIndexerScratchCaps(**common, active_sm_count=24)
    )
    plan_reserve_24 = plan_indexer_scratch(
        B12XIndexerScratchCaps(**common, reserve_sms=total_sms - 24)
    )

    assert plan_active_24.scratch_specs() == plan_reserve_24.scratch_specs()
    assert plan_active_24.inner.nbytes == plan_reserve_24.inner.nbytes
    assert plan_active_24.inner.nbytes < plan_full.inner.nbytes

    with pytest.raises(ValueError, match="active_sm_count exceeds device SM count"):
        plan_indexer_scratch(
            B12XIndexerScratchCaps(**common, active_sm_count=total_sms + 1)
        )
    with pytest.raises(ValueError, match=r"reserve_sms must be in \[0, 24\)"):
        plan_indexer_scratch(
            B12XIndexerScratchCaps(**common, active_sm_count=24, reserve_sms=24)
        )
