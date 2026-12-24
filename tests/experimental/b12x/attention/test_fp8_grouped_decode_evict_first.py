"""Contract, ptxas, and GB10/SM12x GPU verification for L2::evict_first in fp8_grouped_decode."""

from __future__ import annotations

import ast
import contextlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MOD_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "dsa_indexer"
    / "fp8_grouped_decode.py"
)


def _find_ptxas_12_9_or_newer() -> str | None:
    ptxas = shutil.which("ptxas")
    if ptxas is None:
        return None
    out = subprocess.check_output([ptxas, "--version"], text=True)
    m = re.search(r"release\s+(\d+)\.(\d+)", out)
    if not m:
        return None
    return ptxas if (int(m.group(1)), int(m.group(2))) >= (12, 9) else None


def test_fp8_grouped_decode_evict_first_contract_and_compile_version():
    """Verify 256B+evict_first helper safety, hoisted policy, and bumped score compile version."""
    src = _MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Helper masks smem_addr to 20 bits and sets has_side_effects=True.
    helper_fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_cp_async4_shared_global_l2_256b_l2hint"
        ),
        None,
    )
    assert helper_fn is not None
    asm_calls = [
        n
        for n in ast.walk(helper_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(asm_calls) == 1
    asm_str = ast.literal_eval(asm_calls[0].args[2])
    assert "and.b32 sm, $0, 0x000fffff;" in asm_str
    assert (
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [sm], [$1], 16, $2;"
        in asm_str
    )
    side_kw = next(
        (kw for kw in asm_calls[0].keywords if kw.arg == "has_side_effects"), None
    )
    assert side_kw is not None and ast.literal_eval(side_kw.value) is True

    # 2. _issue_4page_step_range issues 4x L2::256B+evict_first K loads + 1x evict_first scale load.
    step_fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_issue_4page_step_range"
    )
    k_calls = 0
    s_calls = 0
    for n in ast.walk(step_fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "_cp_async4_shared_global_l2_256b_l2hint":
                k_calls += 1
            elif n.func.id == "cp_async4_shared_global_l2hint":
                s_calls += 1
    assert k_calls == 4 and s_calls == 1

    # 3. score_spec version bumped to >= 4.
    found_score_ver = None
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "from_key"
            and len(n.args) >= 2
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value == "attention.dsa_indexer.fp8_grouped_score"
        ):
            found_score_ver = ast.literal_eval(n.args[1])
    assert isinstance(found_score_ver, int) and found_score_ver >= 4


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_ptxas_assembles_cp_async_l2_256b_cache_hint(arch: str):
    """Verify cp.async.cg.shared.global.L2::256B.L2::cache_hint assembles on sm_120a and sm_121a."""
    ptxas = _find_ptxas_12_9_or_newer()
    if ptxas is None:
        pytest.skip("ptxas >= 12.9 not found in PATH")

    ptx = f"""
.version 8.8
.target {arch}
.address_size 64

.visible .entry smoke_cp_async_256b_l2hint(
    .param .u64 p_src,
    .param .u32 p_smem
)
{{
    .reg .u64 %src, %pol;
    .reg .u32 %s, %sm;
    ld.param.u64 %src, [p_src];
    ld.param.u32 %s, [p_smem];
    createpolicy.fractional.L2::evict_first.b64 %pol, 1.0;
    and.b32 %sm, %s, 0x000fffff;
    cp.async.cg.shared.global.L2::256B.L2::cache_hint [%sm], [%src], 16, %pol;
    cp.async.commit_group;
    cp.async.wait_all;
    ret;
}}
"""
    with tempfile.TemporaryDirectory(prefix="b12x_ptxas_256b_") as td:
        ptx_path = Path(td) / "smoke.ptx"
        cubin_path = Path(td) / "smoke.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")
        proc = subprocess.run(
            [ptxas, f"-arch={arch}", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"ptxas failed for {arch}: {proc.stderr}"
        assert cubin_path.exists() and cubin_path.stat().st_size > 0


def _reference_dsa_scores(
    q_bytes: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_ids: torch.Tensor,
    seqlens: torch.Tensor,
    page_size: int = 64,
    head_dim: int = 128,
) -> torch.Tensor:
    """Exact FP32 reference for planar-FP8 grouped DSA indexer scores."""
    q_f32 = q_bytes.view(torch.float8_e4m3fn).to(torch.float32)  # [T, H, D]
    k_raw = (
        index_k_cache[:, : page_size * head_dim]
        .view(-1, page_size, head_dim)
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    k_sc = index_k_cache[:, page_size * head_dim :].view(
        torch.float32
    )  # [P, page_size]
    k_full = k_raw * k_sc.unsqueeze(-1)
    T = q_bytes.shape[0]
    max_len = int(seqlens.max().item())
    scores = torch.full(
        (T, max_len), -float("inf"), dtype=torch.float32, device=q_bytes.device
    )
    for t in range(T):
        req = int(request_ids[t].item())
        L = int(seqlens[t].item())
        pages = page_table[req, : (L + page_size - 1) // page_size]
        k_seq = k_full[pages].reshape(-1, head_dim)[:L]  # [L, D]
        dots = torch.matmul(q_f32[t], k_seq.T)  # [H, L]
        rel = torch.relu(dots)
        scores[t, :L] = (rel * weights[t].unsqueeze(-1)).sum(dim=0)
    return scores


@pytest.mark.parametrize(
    ("B", "Q", "L", "topk", "sm_limit"),
    [
        (1, 1, 4096, 2048, None),
        (4, 1, 4096, 2048, None),
        (1, 4, 4096, 2048, None),
        (1, 1, 4096, 2048, 40),
    ],
    ids=["b1_q1", "b4_q1", "b1_q4", "b1_q1_40sm"],
)
def test_fp8_grouped_decode_evict_first_gpu_parity_and_cudagraph(
    B: int, Q: int, L: int, topk: int, sm_limit: int | None
):
    """Verify FP32 reference top-k parity and CUDAGraph replay across 48-SM and 40-SM paths."""
    require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer.fp8_grouped_decode import (
        fp8_grouped_decode_num_ctas,
        fp8_grouped_decode_scratch_shapes,
        run_fp8_grouped_decode,
    )

    if not dsa_indexer.is_supported():
        pytest.skip("dsa_indexer unsupported on this device")
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_limit is not None and sm_count < sm_limit:
        pytest.skip(f"device has fewer than {sm_limit} SMs")

    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    T, H, D, P = B * Q, 14, 128, 64
    ppr = (L + P - 1) // P
    num_pages = B * ppr
    row_bytes = P * D + P * 4

    q_fp8 = (torch.randn(T, H, D, device=dev) * 0.5).to(torch.float8_e4m3fn)
    q_bytes = q_fp8.view(torch.uint8).contiguous()
    weights = torch.rand(T, H, dtype=torch.float32, device=dev) + 0.1
    k_fp8 = (torch.randn(num_pages, P, D, device=dev) * 0.5).to(torch.float8_e4m3fn)
    k_scales = torch.rand(num_pages, P, dtype=torch.float32, device=dev) + 0.25
    index_k_cache = torch.empty((num_pages, row_bytes), dtype=torch.uint8, device=dev)
    index_k_cache[:, : P * D].copy_(k_fp8.view(torch.uint8).reshape(num_pages, P * D))
    index_k_cache[:, P * D :].view(torch.float32).copy_(k_scales)

    page_table = torch.arange(num_pages, dtype=torch.int32, device=dev).view(B, ppr)
    request_ids = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(Q)
    seqlens = torch.full((T,), L, dtype=torch.int32, device=dev)

    ref_scores = _reference_dsa_scores(
        q_bytes, weights, index_k_cache, page_table, request_ids, seqlens
    )
    ref_vals, _ = torch.topk(ref_scores, k=topk, dim=-1)

    ctx = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with ctx:
        out_idx = torch.full((T, topk), -1, dtype=torch.int32, device=dev)
        out_sc = torch.full((T, topk), float("nan"), dtype=torch.float32, device=dev)
        run_fp8_grouped_decode(
            q_bytes=q_bytes,
            weights=weights,
            index_k_cache=index_k_cache,
            page_table=page_table,
            request_ids=request_ids,
            seqlens=seqlens,
            active_width=None,
            topk=topk,
            out_indices=out_idx,
            out_scores=out_sc,
        )
        torch.cuda.synchronize()
        assert (out_idx >= 0).all() and (out_idx < L).all()
        assert torch.isfinite(out_sc).all()
        # Check selected indices match reference top-k score set closely
        gathered = torch.gather(ref_scores, 1, out_idx.to(torch.int64))
        got_sorted = torch.sort(gathered, dim=-1, descending=True).values
        torch.testing.assert_close(got_sorted, ref_vals, rtol=1e-2, atol=1e-2)

        # CUDAGraph capture + replay
        out_idx_g = torch.full((T, topk), -1, dtype=torch.int32, device=dev)
        out_sc_g = torch.full((T, topk), float("nan"), dtype=torch.float32, device=dev)
        launchers: dict[object, object] = {}
        run_fp8_grouped_decode(
            q_bytes=q_bytes,
            weights=weights,
            index_k_cache=index_k_cache,
            page_table=page_table,
            request_ids=request_ids,
            seqlens=seqlens,
            active_width=None,
            topk=topk,
            out_indices=out_idx_g,
            out_scores=out_sc_g,
            launcher_sink=launchers,
        )
        torch.cuda.synchronize()
        # Verify scratch-backed graph replay matches eager top-k score multiset
        num_ctas = fp8_grouped_decode_num_ctas(max_q_rows=T, device=dev)
        (cp_sh, cp_dt), (sc_sh, sc_dt), (gm_sh, gm_dt) = (
            fp8_grouped_decode_scratch_shapes(
                max_q_rows=T, topk=topk, num_ctas=num_ctas
            )
        )
        carry_pairs = torch.empty(cp_sh, dtype=cp_dt, device=dev)
        split_counts = torch.empty(sc_sh, dtype=sc_dt, device=dev)
        group_meta = torch.empty(gm_sh, dtype=gm_dt, device=dev)
        # Warm once to cache launchers
        run_fp8_grouped_decode(
            q_bytes=q_bytes,
            weights=weights,
            index_k_cache=index_k_cache,
            page_table=page_table,
            request_ids=request_ids,
            seqlens=seqlens,
            active_width=None,
            topk=topk,
            out_indices=out_idx_g,
            out_scores=out_sc_g,
            carry_pairs=carry_pairs,
            split_counts=split_counts,
            group_meta=group_meta,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_fp8_grouped_decode(
                q_bytes=q_bytes,
                weights=weights,
                index_k_cache=index_k_cache,
                page_table=page_table,
                request_ids=request_ids,
                seqlens=seqlens,
                active_width=None,
                topk=topk,
                out_indices=out_idx_g,
                out_scores=out_sc_g,
                carry_pairs=carry_pairs,
                split_counts=split_counts,
                group_meta=group_meta,
            )
        out_idx_g.fill_(-1)
        out_sc_g.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(
            torch.sort(out_idx_g, dim=-1).values,
            torch.sort(out_idx, dim=-1).values,
        )
