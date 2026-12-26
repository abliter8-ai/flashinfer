"""CPU and CUDA regressions for active SM count sizing in shared attention workspaces."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.fused_indexer_scratch import (
    _COOP_STATE_WORDS,
    fused_indexer_scratch_capacity,
    fused_indexer_scratch_max_rows,
)
from b12x.attention._shared.workspace import (
    B12XAttentionWorkspace,
    _resolve_paged_indexer_persistent_ctas,
)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cap = torch.cuda.get_device_capability(0)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip(f"requires SM120 or SM121, got {cap}")
    return torch.device("cuda", 0)


def _make_unallocated_cuda_workspace(
    *,
    device: torch.device,
    use_cuda_graph: bool = True,
    topk: int = 512,
    num_q_heads: int = 64,
    max_paged_q_rows: int = 8,
    max_page_table_width: int = 64,
) -> B12XAttentionWorkspace:
    return B12XAttentionWorkspace(
        mode="decode",
        device=device,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        num_q_heads=num_q_heads,
        indexer_num_q_heads=num_q_heads,
        head_dim=576,
        v_head_dim=512,
        topk=topk,
        indexer_topk=topk,
        max_page_table_width=max_page_table_width,
        max_total_q=max_paged_q_rows,
        max_batch=max_paged_q_rows,
        max_paged_q_rows=max_paged_q_rows,
        use_cuda_graph=use_cuda_graph,
    )


def _expected_runtime_metadata_nbytes(
    *, max_paged_q_rows: int, max_page_table_width: int, num_sms: int
) -> int:
    return (
        max_paged_q_rows * max_page_table_width * 4
        + max_paged_q_rows * 4
        + 4
        + (num_sms + 1) * 2 * 4
    )


def _patch_fake_cuda_allocators(monkeypatch: pytest.MonkeyPatch) -> None:
    real_empty = torch.empty
    real_zeros = torch.zeros

    def _fake_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return real_empty(*args, **kwargs)

    def _fake_zeros(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            kwargs = {**kwargs, "device": "cpu"}
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "zeros", _fake_zeros)


def test_workspace_import_is_lazy_without_cutlass() -> None:
    """Importing workspace.py must not eagerly import cutlass or cuda.bindings."""
    repo_root = Path(__file__).resolve().parents[4]
    compat_dir = repo_root / "flashinfer" / "experimental" / "b12x" / "_compat"
    code = """
import importlib.abc
import sys

class _BlockRuntimeModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in {"cutlass", "cuda"}:
            raise ModuleNotFoundError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockRuntimeModules())
import b12x.attention._shared.workspace as ws

assert ws._resolve_paged_indexer_persistent_ctas(
    device=ws.torch.device("cpu"), q_rows=1
) == 1
assert "cutlass" not in sys.modules
assert "cuda" not in sys.modules
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{compat_dir}:{repo_root}" + (
        f":{existing_pp}" if existing_pp else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0


def test_workspace_active_sm_cpu_mock_188_to_40_and_32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All five workspace.py SM-count sites honor limit_active_sm_count on CPU mocks."""
    import b12x._lib.utils.device as device_utils

    dev = torch.device("cuda", 0)
    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: props)
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 188)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, stream=None: None
    )
    _patch_fake_cuda_allocators(monkeypatch)

    # 1. _resolve_paged_indexer_persistent_ctas
    assert (
        _resolve_paged_indexer_persistent_ctas(device=torch.device("cpu"), q_rows=1)
        == 1
    )
    assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=1) == 188 * 4
    assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=4) == 188 * 2
    with device_utils.limit_active_sm_count(40, device=0):
        assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=1) == 160
        assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=3) == 160
        assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=4) == 80
        assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=16) == 80
    with device_utils.limit_active_sm_count(32, device=0):
        assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=1) == 128
        assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=4) == 64

    # 2. runtime_metadata_nbytes (unallocated) + _allocate_paged_indexer_runtime_metadata
    ws_unalloc = _make_unallocated_cuda_workspace(
        device=dev, use_cuda_graph=True, max_paged_q_rows=8, max_page_table_width=64
    )
    assert ws_unalloc.runtime_metadata_nbytes() == _expected_runtime_metadata_nbytes(
        max_paged_q_rows=8, max_page_table_width=64, num_sms=188
    )
    with device_utils.limit_active_sm_count(40, device=0):
        assert (
            ws_unalloc.runtime_metadata_nbytes()
            == _expected_runtime_metadata_nbytes(
                max_paged_q_rows=8, max_page_table_width=64, num_sms=40
            )
        )
        ws_unalloc._allocate_paged_indexer_runtime_metadata()
        assert ws_unalloc.paged_indexer_schedule_metadata_runtime is not None
        assert tuple(ws_unalloc.paged_indexer_schedule_metadata_runtime.shape) == (
            41,
            2,
        )
    # Once allocated at 40 SMs, runtime_metadata_nbytes reports the allocated buffer size.
    assert ws_unalloc.runtime_metadata_nbytes() == _expected_runtime_metadata_nbytes(
        max_paged_q_rows=8, max_page_table_width=64, num_sms=40
    )

    ws_32 = _make_unallocated_cuda_workspace(
        device=dev, use_cuda_graph=True, max_paged_q_rows=8, max_page_table_width=64
    )
    with device_utils.limit_active_sm_count(32, device=0):
        ws_32._allocate_paged_indexer_runtime_metadata()
        assert ws_32.paged_indexer_schedule_metadata_runtime is not None
        assert tuple(ws_32.paged_indexer_schedule_metadata_runtime.shape) == (33, 2)
        assert ws_32.runtime_metadata_nbytes() == _expected_runtime_metadata_nbytes(
            max_paged_q_rows=8, max_page_table_width=64, num_sms=32
        )

    ws_no_graph = _make_unallocated_cuda_workspace(device=dev, use_cuda_graph=False)
    assert ws_no_graph.runtime_metadata_nbytes() == 0

    ws_cpu = _make_unallocated_cuda_workspace(
        device=torch.device("cpu"),
        use_cuda_graph=True,
        max_paged_q_rows=8,
        max_page_table_width=64,
    )
    assert ws_cpu.runtime_metadata_nbytes() == _expected_runtime_metadata_nbytes(
        max_paged_q_rows=8, max_page_table_width=64, num_sms=1
    )

    # 3 & 4. _reserve_fused_indexer_scratch and get_fused_indexer_scratch
    expected_rows = fused_indexer_scratch_max_rows(
        topk=512, num_heads=64, compute_capability=(12, 0)
    )
    assert expected_rows == 16
    ws_fused_40 = _make_unallocated_cuda_workspace(device=dev, topk=512, num_q_heads=64)
    with device_utils.limit_active_sm_count(40, device=0):
        ws_fused_40._reserve_fused_indexer_scratch()
        pack_v, pack_i, state = ws_fused_40.get_fused_indexer_scratch(topk=512)
        assert pack_v.numel() == 40 * 512
        assert pack_i.numel() == 40 * 512
        assert state.numel() == expected_rows * _COOP_STATE_WORDS

    # Shrinking active SM count (40 -> 32) reuses the cached buffers without reallocating.
    with device_utils.limit_active_sm_count(32, device=0):
        shrunk = ws_fused_40.get_fused_indexer_scratch(topk=512)
        assert shrunk[0] is pack_v
        assert shrunk[1] is pack_i
        assert shrunk[2] is state

    # Growing active SM count (40 -> 188) fails closed instead of returning undersized scratch.
    with pytest.raises(RuntimeError, match="active_sms=188"):
        ws_fused_40.get_fused_indexer_scratch(topk=512)

    ws_fused_32 = _make_unallocated_cuda_workspace(device=dev, topk=512, num_q_heads=64)
    with device_utils.limit_active_sm_count(32, device=0):
        p32_v, p32_i, s32 = ws_fused_32.get_fused_indexer_scratch(topk=512)
        assert p32_v.numel() == 32 * 512
        assert p32_i.numel() == 32 * 512
        assert s32.numel() == expected_rows * _COOP_STATE_WORDS
    with device_utils.limit_active_sm_count(40, device=0):
        with pytest.raises(RuntimeError, match="active_sms=40"):
            ws_fused_32.get_fused_indexer_scratch(topk=512)


def test_workspace_active_sm_cpu_green_context_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All five workspace.py sites honor CUDA Green Context SM partitions directly."""
    import b12x._lib.utils.device as device_utils

    dev = torch.device("cuda", 0)
    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: props)
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 188)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, stream=None: 40
    )
    _patch_fake_cuda_allocators(monkeypatch)

    assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=1) == 160
    assert _resolve_paged_indexer_persistent_ctas(device=dev, q_rows=4) == 80

    ws = _make_unallocated_cuda_workspace(
        device=dev,
        use_cuda_graph=True,
        topk=512,
        num_q_heads=64,
        max_paged_q_rows=4,
        max_page_table_width=32,
    )
    assert ws.runtime_metadata_nbytes() == _expected_runtime_metadata_nbytes(
        max_paged_q_rows=4, max_page_table_width=32, num_sms=40
    )
    ws._allocate_paged_indexer_runtime_metadata()
    assert ws.paged_indexer_schedule_metadata_runtime is not None
    assert tuple(ws.paged_indexer_schedule_metadata_runtime.shape) == (41, 2)

    pack_v, pack_i, _ = ws.get_fused_indexer_scratch(topk=512)
    assert pack_v.numel() == 40 * 512
    assert pack_i.numel() == 40 * 512


def _fp8_golden_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    page_table: torch.Tensor,
    seqlens: torch.Tensor,
    topk: int,
) -> list[torch.Tensor]:
    q_f = q_fp8.float()
    k_f = k_fp8.float()
    page_size = int(k_fp8.shape[1])
    out_vals: list[torch.Tensor] = []
    for r in range(int(q_fp8.shape[0])):
        sl = int(seqlens[r].item())
        npages = (sl + page_size - 1) // page_size
        pids = page_table[r, :npages].long()
        k_seq = k_f[pids].reshape(-1, 128)[:sl]
        ks_seq = k_scales[pids].reshape(-1)[:sl]
        dots = torch.einsum("hd,td->ht", q_f[r], k_seq)
        scores = (torch.relu(dots) * weights[r, :, None]).sum(dim=0) * ks_seq
        vals, _ = torch.topk(scores, min(topk, sl))
        out_vals.append(vals)
    return out_vals


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_workspace_active_sm_cuda_sizing_and_schedule_metadata() -> None:
    """Live CUDA workspaces shrink CTA counts, fused scratch, and schedule metadata proportionally."""
    from b12x._lib.utils.device import (
        get_active_sm_count,
        get_num_sm,
        limit_active_sm_count,
    )
    from b12x.attention.dsa_indexer._impl import build_paged_mqa_schedule_metadata

    device = _require_sm12x()
    physical_sms = int(get_num_sm(device))
    limits = [sm for sm in (40, 32) if sm < physical_sms]
    if not limits:
        pytest.skip(f"device exposes only {physical_sms} SMs")

    topk = 512
    num_heads = 32
    max_q = 4
    max_pages = 32

    ws_full = B12XAttentionWorkspace.for_fixed_capacity(
        mode="decode",
        device=device,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        num_q_heads=num_heads,
        indexer_num_q_heads=num_heads,
        head_dim=576,
        v_head_dim=512,
        topk=topk,
        max_page_table_width=max_pages,
        max_total_q=max_q,
        max_batch=max_q,
        max_paged_q_rows=max_q,
        use_cuda_graph=True,
    )
    assert ws_full.paged_indexer_schedule_metadata_runtime is not None
    assert tuple(ws_full.paged_indexer_schedule_metadata_runtime.shape) == (
        physical_sms + 1,
        2,
    )
    full_pack_v, full_pack_i, _ = ws_full.get_fused_indexer_scratch(topk=topk)
    assert full_pack_v.numel() == physical_sms * topk
    assert full_pack_i.numel() == physical_sms * topk
    full_meta_bytes = ws_full.runtime_metadata_nbytes()
    assert _resolve_paged_indexer_persistent_ctas(device=device, q_rows=1) == (
        physical_sms * 4
    )
    assert _resolve_paged_indexer_persistent_ctas(device=device, q_rows=4) == (
        physical_sms * 2
    )

    seqlens = torch.tensor([512, 1024, 1536, 2048], dtype=torch.int32, device=device)
    workspaces_by_limit: dict[int, B12XAttentionWorkspace] = {}
    for sm_limit in limits:
        with limit_active_sm_count(sm_limit, device=device):
            assert get_active_sm_count(device) == sm_limit
            assert _resolve_paged_indexer_persistent_ctas(device=device, q_rows=1) == (
                sm_limit * 4
            )
            assert _resolve_paged_indexer_persistent_ctas(device=device, q_rows=4) == (
                sm_limit * 2
            )

            ws = B12XAttentionWorkspace.for_fixed_capacity(
                mode="decode",
                device=device,
                dtype=torch.bfloat16,
                kv_dtype=torch.uint8,
                num_q_heads=num_heads,
                indexer_num_q_heads=num_heads,
                head_dim=576,
                v_head_dim=512,
                topk=topk,
                max_page_table_width=max_pages,
                max_total_q=max_q,
                max_batch=max_q,
                max_paged_q_rows=max_q,
                use_cuda_graph=True,
            )
            workspaces_by_limit[sm_limit] = ws
            assert ws.paged_indexer_schedule_metadata_runtime is not None
            assert tuple(ws.paged_indexer_schedule_metadata_runtime.shape) == (
                sm_limit + 1,
                2,
            )
            assert full_meta_bytes - ws.runtime_metadata_nbytes() == (
                (physical_sms - sm_limit) * 2 * 4
            )

            pack_v, pack_i, state = ws.get_fused_indexer_scratch(topk=topk)
            expected_pack, expected_state = fused_indexer_scratch_capacity(
                fused_indexer_scratch_max_rows(
                    topk=topk,
                    num_heads=num_heads,
                    compute_capability=torch.cuda.get_device_capability(device),
                ),
                topk,
                sm_limit,
            )
            assert pack_v.numel() == expected_pack == sm_limit * topk
            assert pack_i.numel() == expected_pack == sm_limit * topk
            assert state.numel() == expected_state
            assert (full_pack_v.nbytes + full_pack_i.nbytes) - (
                pack_v.nbytes + pack_i.nbytes
            ) == (physical_sms - sm_limit) * topk * 8

            sched = build_paged_mqa_schedule_metadata(
                seqlens,
                block_kv=64,
                num_sms=get_active_sm_count(device),
                out=ws.paged_indexer_schedule_metadata_runtime,
            )
            assert (
                sched.data_ptr()
                == ws.paged_indexer_schedule_metadata_runtime.data_ptr()
            )
            assert tuple(sched.shape) == (sm_limit + 1, 2)

    # Shrinking (40 -> 32) reuses cached fused scratch; growing (32 -> 40) fails closed.
    if 40 in workspaces_by_limit and 32 in workspaces_by_limit:
        ws_40 = workspaces_by_limit[40]
        ws_32 = workspaces_by_limit[32]
        with limit_active_sm_count(40, device=device):
            ptr_40 = ws_40.get_fused_indexer_scratch(topk=topk)[0].data_ptr()
        with limit_active_sm_count(32, device=device):
            assert ws_40.get_fused_indexer_scratch(topk=topk)[0].data_ptr() == ptr_40
        with limit_active_sm_count(40, device=device):
            with pytest.raises(RuntimeError, match="active_sms=40"):
                ws_32.get_fused_indexer_scratch(topk=topk)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sm_limit", [40, 32])
def test_workspace_fused_indexer_cuda_eager_and_graph_replay_under_active_sm_limit(
    sm_limit: int,
) -> None:
    """Fused paged indexer using workspace scratch matches reference eagerly and under CUDAGraph."""
    from b12x._lib.utils.device import get_num_sm, limit_active_sm_count
    from b12x.attention.dsa_indexer.fused_indexer import run_fused_paged_indexer

    device = _require_sm12x()
    if sm_limit >= int(get_num_sm(device)):
        pytest.skip(f"sm_limit={sm_limit} >= physical SMs {get_num_sm(device)}")

    rows, heads, topk, pages = 4, 32, 512, 32
    seqlen = pages * 64
    gen = torch.Generator(device="cpu").manual_seed(1701 + sm_limit)
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=gen) / 3)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = torch.randn((rows, heads), generator=gen, dtype=torch.float32).to(device)
    k_fp8 = (
        (torch.randn((rows * pages, 64, 128), generator=gen) / 3)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    k_scales = (
        torch.rand((rows * pages, 64), generator=gen, dtype=torch.float32).to(device)
        + 0.1
    )
    page_table = (
        torch.arange(rows * pages, dtype=torch.int32, device=device)
        .view(rows, pages)
        .contiguous()
    )
    seqlens = torch.full((rows,), seqlen, dtype=torch.int32, device=device)
    ref_vals = _fp8_golden_topk(
        q_fp8, weights, k_fp8, k_scales, page_table, seqlens, topk
    )

    # Baseline unrestricted execution using an unrestricted workspace.
    ws_full = B12XAttentionWorkspace.for_fixed_capacity(
        mode="decode",
        device=device,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        num_q_heads=heads,
        indexer_num_q_heads=heads,
        head_dim=576,
        v_head_dim=512,
        topk=topk,
        max_page_table_width=pages,
        max_total_q=rows,
        max_batch=rows,
        max_paged_q_rows=rows,
        use_cuda_graph=True,
    )
    full_pack_v, full_pack_i, full_state = ws_full.get_fused_indexer_scratch(topk=topk)
    full_out_i = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    full_out_v = torch.full(
        (rows, topk), float("nan"), dtype=torch.float32, device=device
    )
    run_fused_paged_indexer(
        q_bytes=q_fp8.view(torch.uint8),
        weights=weights,
        k_quant_bytes=k_fp8.view(torch.uint8),
        k_scales=k_scales,
        real_page_table=page_table,
        seqlens=seqlens,
        num_heads=heads,
        topk=topk,
        out_indices=full_out_i,
        out_values=full_out_v,
        pack_values=full_pack_v,
        pack_indices=full_pack_i,
        merge_state=full_state,
    )
    torch.cuda.synchronize(device)

    with limit_active_sm_count(sm_limit, device=device):
        ws_lim = B12XAttentionWorkspace.for_fixed_capacity(
            mode="decode",
            device=device,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            num_q_heads=heads,
            indexer_num_q_heads=heads,
            head_dim=576,
            v_head_dim=512,
            topk=topk,
            max_page_table_width=pages,
            max_total_q=rows,
            max_batch=rows,
            max_paged_q_rows=rows,
            use_cuda_graph=True,
        )
        pack_v, pack_i, merge_state = ws_lim.get_fused_indexer_scratch(topk=topk)
        assert pack_v.numel() == sm_limit * topk
        assert pack_i.numel() == sm_limit * topk

        eager_out_i = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        eager_out_v = torch.full(
            (rows, topk), float("nan"), dtype=torch.float32, device=device
        )
        run_fused_paged_indexer(
            q_bytes=q_fp8.view(torch.uint8),
            weights=weights,
            k_quant_bytes=k_fp8.view(torch.uint8),
            k_scales=k_scales,
            real_page_table=page_table,
            seqlens=seqlens,
            num_heads=heads,
            topk=topk,
            out_indices=eager_out_i,
            out_values=eager_out_v,
            pack_values=pack_v,
            pack_indices=pack_i,
            merge_state=merge_state,
        )
        torch.cuda.synchronize(device)

        # Capture and replay under CUDAGraph with the active-SM-sized workspace scratch.
        graph_out_i = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        graph_out_v = torch.full(
            (rows, topk), float("nan"), dtype=torch.float32, device=device
        )
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            # Warmup on capture stream before graph capture.
            run_fused_paged_indexer(
                q_bytes=q_fp8.view(torch.uint8),
                weights=weights,
                k_quant_bytes=k_fp8.view(torch.uint8),
                k_scales=k_scales,
                real_page_table=page_table,
                seqlens=seqlens,
                num_heads=heads,
                topk=topk,
                out_indices=graph_out_i,
                out_values=graph_out_v,
                pack_values=pack_v,
                pack_indices=pack_i,
                merge_state=merge_state,
                merge_state_preinitialized=True,
            )
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                run_fused_paged_indexer(
                    q_bytes=q_fp8.view(torch.uint8),
                    weights=weights,
                    k_quant_bytes=k_fp8.view(torch.uint8),
                    k_scales=k_scales,
                    real_page_table=page_table,
                    seqlens=seqlens,
                    num_heads=heads,
                    topk=topk,
                    out_indices=graph_out_i,
                    out_values=graph_out_v,
                    pack_values=pack_v,
                    pack_indices=pack_i,
                    merge_state=merge_state,
                    merge_state_preinitialized=True,
                )
        torch.cuda.current_stream(device).wait_stream(capture_stream)

        for _ in range(2):
            graph_out_i.fill_(-1)
            graph_out_v.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(
                torch.sort(graph_out_v, dim=-1, descending=True).values,
                torch.sort(eager_out_v, dim=-1, descending=True).values,
            )
            assert torch.equal(
                torch.sort(graph_out_i, dim=-1).values,
                torch.sort(eager_out_i, dim=-1).values,
            )

    for r in range(rows):
        eager_sorted = torch.sort(eager_out_v[r], descending=True).values
        full_sorted = torch.sort(full_out_v[r], descending=True).values
        assert torch.equal(eager_sorted, full_sorted)
        torch.testing.assert_close(eager_sorted, ref_vals[r], atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sm_limit", [40, 32])
def test_workspace_paged_indexer_schedule_metadata_cuda_under_active_sm_limit(
    sm_limit: int,
) -> None:
    """Scheduled paged-indexer logits using workspace runtime schedule metadata match unrestricted output."""
    from b12x._lib.utils.device import (
        get_active_sm_count,
        get_num_sm,
        limit_active_sm_count,
    )
    from b12x.attention.dsa_indexer._impl import build_paged_mqa_schedule_metadata
    from b12x.attention.dsa_indexer.kernel import (
        _SCHEDULE_MIN_PAGES,
        _should_use_schedule_multi_row_kernel,
        run_paged_logits_kernel,
    )
    from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference

    device = _require_sm12x()
    if sm_limit >= int(get_num_sm(device)):
        pytest.skip(f"sm_limit={sm_limit} >= physical SMs {get_num_sm(device)}")

    rows, heads, pages = 4, 32, max(_SCHEDULE_MIN_PAGES, 1024)
    page_size = 64
    pool_pages = 256
    assert _should_use_schedule_multi_row_kernel(q_rows=rows, max_pages=pages)

    gen = torch.Generator(device="cpu").manual_seed(2026 + sm_limit)
    q_fp8 = (
        (torch.randn((rows, heads, 128), generator=gen) / 3)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = torch.randn((rows, heads), generator=gen, dtype=torch.float32).to(device)
    k_bf16 = (
        (torch.randn((pool_pages * page_size, 128), generator=gen) / 3)
        .to(torch.bfloat16)
        .to(device)
    )
    index_k_cache = pack_index_k_cache_reference(k_bf16, page_size=page_size)
    page_table = (
        torch.randint(0, pool_pages, (rows, pages), generator=gen, dtype=torch.int32)
        .to(device)
        .contiguous()
    )
    seqlens = torch.tensor(
        [
            pages * page_size,
            pages * page_size - 17,
            (pages - 128) * page_size + 13,
            (pages // 2) * page_size + 19,
        ],
        dtype=torch.int32,
        device=device,
    )

    ws_full = B12XAttentionWorkspace.for_contract(
        mode="decode",
        device=device,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        num_q_heads=heads,
        indexer_num_q_heads=heads,
        head_dim=576,
        v_head_dim=512,
        topk=512,
        max_page_table_width=pages,
        max_total_q=rows,
        max_batch=rows,
        max_paged_q_rows=rows,
        use_cuda_graph=True,
    )
    assert ws_full.paged_indexer_schedule_metadata_runtime is not None
    build_paged_mqa_schedule_metadata(
        seqlens,
        block_kv=page_size,
        num_sms=get_active_sm_count(device),
        out=ws_full.paged_indexer_schedule_metadata_runtime,
    )
    ref_logits = run_paged_logits_kernel(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=index_k_cache,
        real_page_table=page_table,
        seqlens_per_query=seqlens,
        schedule_metadata=ws_full.paged_indexer_schedule_metadata_runtime,
    )
    torch.cuda.synchronize(device)

    with limit_active_sm_count(sm_limit, device=device):
        ws_lim = B12XAttentionWorkspace.for_contract(
            mode="decode",
            device=device,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            num_q_heads=heads,
            indexer_num_q_heads=heads,
            head_dim=576,
            v_head_dim=512,
            topk=512,
            max_page_table_width=pages,
            max_total_q=rows,
            max_batch=rows,
            max_paged_q_rows=rows,
            use_cuda_graph=True,
        )
        assert ws_lim.paged_indexer_schedule_metadata_runtime is not None
        assert tuple(ws_lim.paged_indexer_schedule_metadata_runtime.shape) == (
            sm_limit + 1,
            2,
        )
        # Confirm scheduled dispatch actually enforces schedule_metadata presence.
        with pytest.raises(ValueError, match="schedule_metadata is required"):
            run_paged_logits_kernel(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=index_k_cache,
                real_page_table=page_table,
                seqlens_per_query=seqlens,
                schedule_metadata=None,
            )
        build_paged_mqa_schedule_metadata(
            seqlens,
            block_kv=page_size,
            num_sms=get_active_sm_count(device),
            out=ws_lim.paged_indexer_schedule_metadata_runtime,
        )
        lim_logits = run_paged_logits_kernel(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=index_k_cache,
            real_page_table=page_table,
            seqlens_per_query=seqlens,
            schedule_metadata=ws_lim.paged_indexer_schedule_metadata_runtime,
        )
        torch.cuda.synchronize(device)

        # Capture and replay the scheduled kernel under CUDAGraph using workspace metadata.
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            _ = run_paged_logits_kernel(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=index_k_cache,
                real_page_table=page_table,
                seqlens_per_query=seqlens,
                schedule_metadata=ws_lim.paged_indexer_schedule_metadata_runtime,
            )
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                graph_logits = run_paged_logits_kernel(
                    q_fp8=q_fp8,
                    weights=weights,
                    index_k_cache=index_k_cache,
                    real_page_table=page_table,
                    seqlens_per_query=seqlens,
                    schedule_metadata=ws_lim.paged_indexer_schedule_metadata_runtime,
                )
        torch.cuda.current_stream(device).wait_stream(capture_stream)

        for _ in range(2):
            graph_logits.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(graph_logits, ref_logits)

    assert torch.equal(lim_logits, ref_logits)
