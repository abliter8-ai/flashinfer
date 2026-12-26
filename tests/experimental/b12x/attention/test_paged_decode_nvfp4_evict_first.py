"""Contract, ptxas, SASS, and GB10/SM12x GPU verification for NVFP4 KV L2::evict_first loads."""

from __future__ import annotations

import ast
import contextlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x
from ..test_sm120_decode_pdl import _extract_em_cuda_cubins, _find_cuobjdump

_REPO_ROOT = Path(__file__).resolve().parents[4]
_NVFP4_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "_shared"
    / "nvfp4.py"
)
_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "paged_decode"
    / "_kernel.py"
)
_PREP_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "paged_decode"
    / "_preparation.py"
)


def _find_ptxas_12_9_or_newer() -> str | None:
    candidates: list[str] = []
    which = shutil.which("ptxas")
    if which:
        candidates.append(which)
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            candidates.append(str(Path(root) / "bin" / "ptxas"))
    for root in sorted(Path("/usr/local").glob("cuda*"), reverse=True):
        candidates.append(str(root / "bin" / "ptxas"))
    seen: set[str] = set()
    for ptxas in candidates:
        if ptxas in seen or not Path(ptxas).is_file():
            continue
        seen.add(ptxas)
        out = subprocess.check_output([ptxas, "--version"], text=True)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m and (int(m.group(1)), int(m.group(2))) >= (12, 9):
            return ptxas
    return None


def test_compile_version_bumped_for_nvfp4_evict_first():
    """Verify paged_decode._preparation bumped _COMPILE_VERSION past 11."""
    tree = ast.parse(_PREP_PATH.read_text(encoding="utf-8"))
    version = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_COMPILE_VERSION":
                    version = ast.literal_eval(node.value)
    assert isinstance(version, int) and version >= 12


def test_nvfp4_evict_first_helper_and_call_sites():
    """Verify 8-byte helper safety constraints and all 12 _cp_async_2d call sites."""
    nvfp4_src = _NVFP4_PATH.read_text(encoding="utf-8")
    tree = ast.parse(nvfp4_src)

    # 1. Verify _cp_async_u64_shared_global_l2hint masks smem_addr and sets has_side_effects=True.
    u64_fn = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_cp_async_u64_shared_global_l2hint"
        ),
        None,
    )
    assert u64_fn is not None, "missing _cp_async_u64_shared_global_l2hint helper"
    asm_calls = [
        n
        for n in ast.walk(u64_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(asm_calls) == 1
    asm_call = asm_calls[0]
    asm_str = ast.literal_eval(asm_call.args[2])
    assert "and.b32 sm, $0, 0x000fffff;" in asm_str
    assert "cp.async.ca.shared.global.L2::cache_hint [sm], [$1], 8, $2;" in asm_str
    side_effects_kw = next(
        (kw for kw in asm_call.keywords if kw.arg == "has_side_effects"), None
    )
    assert (
        side_effects_kw is not None and ast.literal_eval(side_effects_kw.value) is True
    )

    # 2. Verify all 12 _cp_async_2d calls in run_kv_producer_loop pass use_evict_first and cache_policy.
    loop_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_kv_producer_loop"
    )
    cp_calls = [
        n
        for n in ast.walk(loop_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_cp_async_2d"
    ]
    assert len(cp_calls) == 12
    k_count = 0
    v_count = 0
    for call in cp_calls:
        kws = {kw.arg: kw.value for kw in call.keywords}
        assert "use_evict_first" in kws and "cache_policy" in kws
        assert isinstance(kws["use_evict_first"], ast.Name)
        if kws["use_evict_first"].id == "use_evict_first_k":
            k_count += 1
        elif kws["use_evict_first"].id == "use_evict_first_v":
            v_count += 1
    assert k_count == 6 and v_count == 6

    # 3. Verify paged_decode/_kernel.py passes both flags to run_kv_producer_loop.
    k_tree = ast.parse(_KERNEL_PATH.read_text(encoding="utf-8"))
    prod_calls = [
        n
        for n in ast.walk(k_tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "run_kv_producer_loop"
    ]
    assert len(prod_calls) == 1
    pkws = {kw.arg for kw in prod_calls[0].keywords}
    assert {"use_evict_first_k", "use_evict_first_v"}.issubset(pkws)


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_ptxas_assembles_u64_cp_async_l2hint(arch: str):
    """Verify the 8-byte masked cp.async.ca.shared.global.L2::cache_hint PTX assembles cleanly."""
    ptxas = _find_ptxas_12_9_or_newer()
    if ptxas is None:
        pytest.skip("ptxas >= 12.9 not found in PATH")

    ptx = f"""
.version 8.8
.target {arch}
.address_size 64

.visible .entry smoke_cp_async_u64_l2hint(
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
    cp.async.ca.shared.global.L2::cache_hint [%sm], [%src], 8, %pol;
    cp.async.commit_group;
    cp.async.wait_all;
    ret;
}}
"""
    with tempfile.TemporaryDirectory(prefix="b12x_ptxas_u64_") as td:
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


def test_vo_tiles_split_k_normal_v_evict_first_in_sass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Verify D=(512, 256) (vo_tiles=2) emits distinct L2 policy descriptors for K (normal) vs V (evict-first)."""
    require_b12x()
    from b12x._lib.compiler import clear_compile_cache
    from b12x.attention import paged_decode

    if not paged_decode.is_supported():
        pytest.skip("paged_decode is unsupported on this device")
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    from b12x.attention.paged_decode._preparation import compile_paged_decode
    from b12x.attention.paged_decode._tuning import PagedDecodeQuery, default_config

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    cache_dir = tmp_path / "b12x_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    try:
        q = PagedDecodeQuery(
            kv_dtype="nvfp4_4o6kv",
            num_q_heads=16,
            num_kv_heads=2,
            head_dim_qk=512,
            head_dim_vo=256,
            page_size=64,
            max_batch=1,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            has_sinks=False,
            descale_layout="tensor",
            sm_count=sm_count,
        )
        cfg = default_config(q)
        compile_paged_decode(
            tuple(sorted(q.__dict__.items())),
            dict(cfg.__dict__),
            0,
        )
        obj_files = sorted(cache_dir.rglob("*.o"))
        assert obj_files, f"expected compiled .o artifacts in {cache_dir}"
        descs: list[str] = []
        for ob in obj_files:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(ob)):
                cb = tmp_path / f"{ob.stem}_{idx}.cubin"
                cb.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cb)], text=True
                )
                for line in sass.splitlines():
                    if "LDGSTS" in line:
                        m = re.search(r"desc\[(UR\d+)\]", line)
                        if m:
                            descs.append(m.group(1))
        assert len(descs) >= 13, f"expected >= 13 LDGSTS instructions, got {len(descs)}"
        assert len(set(descs)) == 2, (
            f"expected 2 distinct cache descriptors (K normal vs V evict-first), got {descs}"
        )
    finally:
        clear_compile_cache()


def _dequant_nvfp4_fp32(packed: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize packed E2M1 nibbles + E4M3FN block-16 scales to FP32."""
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = lut[(packed & 0x0F).to(torch.int64)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    scales = scales_u8.view(torch.float8_e4m3fn).to(torch.float32)
    scales = scales.repeat_interleave(16, dim=-1)
    return vals * scales


@pytest.mark.parametrize(
    (
        "name",
        "dqk",
        "dvo",
        "kv_dtype",
        "B",
        "Q",
        "L",
        "hs_override",
        "tail_pages",
        "sm_limit",
    ),
    [
        ("d128_hs1", 128, 128, "nvfp4_4o6kv", 2, 1, 1024, None, 0, None),
        ("d128_hs1_40sm", 128, 128, "nvfp4_4o6kv", 2, 1, 1024, None, 0, 40),
        ("d128_hs2", 128, 128, "nvfp4_4o6kv", 2, 1, 1024, 2, 0, None),
        ("d128_tail", 128, 128, "nvfp4_4o6kv", 2, 4, 1024, None, 2, None),
        ("d128_4o6k", 128, 128, "nvfp4_4o6k", 2, 1, 512, None, 0, None),
        ("d192_hs1_u32_scales", 192, 128, "nvfp4_4o6kv", 2, 1, 1024, None, 0, None),
        ("d512x256_vo_tiles2", 512, 256, "nvfp4_4o6kv", 1, 1, 512, None, 0, None),
    ],
)
def test_paged_decode_nvfp4_evict_first_gpu_parity_and_cudagraph(
    name: str,
    dqk: int,
    dvo: int,
    kv_dtype: str,
    B: int,
    Q: int,
    L: int,
    hs_override: int | None,
    tail_pages: int,
    sm_limit: int | None,
):
    """Numerical parity against independent FP32 dequant reference and CUDAGraph replay."""
    require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention import paged_decode
    from b12x.attention.paged_decode._tuning import PagedDecodeQuery, default_config
    from b12x.preparation import PreparationSession, PreparedCall

    if not paged_decode.is_supported():
        pytest.skip("paged_decode is unsupported on this device")
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_limit is not None and sm_count < sm_limit:
        pytest.skip(f"device has fewer than {sm_limit} SMs")

    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    HQ, HKV, PAGE = 16, 2, 64
    GROUP = HQ // HKV
    T = B * Q

    ctx = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with ctx:
        caps = paged_decode.Caps(
            device=dev,
            kv_dtype=kv_dtype,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            head_dim_qk=dqk,
            head_dim_vo=dvo,
            page_size=PAGE,
            max_batch=B,
            max_q_per_req=Q,
            window_left=-1,
            causal=True,
            has_sinks=False,
            descale_layout="tensor",
            tail_pages_per_request=tail_pages,
        )
        override = None
        if hs_override is not None:
            q_obj = PagedDecodeQuery(
                kv_dtype=kv_dtype,
                num_q_heads=HQ,
                num_kv_heads=HKV,
                head_dim_qk=dqk,
                head_dim_vo=dvo,
                page_size=PAGE,
                max_batch=B,
                max_q_per_req=Q,
                window_left=-1,
                causal=True,
                has_sinks=False,
                descale_layout="tensor",
                sm_count=sm_limit or sm_count,
                tail_pages_per_request=tail_pages,
            )
            override = replace(default_config(q_obj), head_splits=hs_override)
        plan = paged_decode.plan(caps, override=override)

        q = torch.randn(T, HQ, dqk, dtype=torch.bfloat16, device=dev) * 0.25
        eff_len = L + Q if tail_pages > 0 else L
        ppr = (L + PAGE - 1) // PAGE
        num_pages = B * ppr
        k_cache = torch.randint(
            0, 256, (num_pages, PAGE, HKV, dqk // 2), dtype=torch.uint8, device=dev
        )
        v_cache = torch.randint(
            0, 256, (num_pages, PAGE, HKV, dvo // 2), dtype=torch.uint8, device=dev
        )
        k_scales = torch.full(
            (num_pages, PAGE, HKV, dqk // 16), 0x38, dtype=torch.uint8, device=dev
        )
        v_scales = torch.full(
            (num_pages, PAGE, HKV, dvo // 16), 0x38, dtype=torch.uint8, device=dev
        )
        page_table = torch.arange(num_pages, dtype=torch.int32, device=dev).view(B, ppr)
        seqlens = torch.full((B,), eff_len, dtype=torch.int32, device=dev)
        cu = torch.arange(0, T + 1, Q, dtype=torch.int32, device=dev)

        tail_k = tail_ks = tail_v = tail_vs = None
        if tail_pages > 0:
            tail_k = torch.randint(
                0,
                256,
                (B * tail_pages, PAGE, HKV, dqk // 2),
                dtype=torch.uint8,
                device=dev,
            )
            tail_v = torch.randint(
                0,
                256,
                (B * tail_pages, PAGE, HKV, dvo // 2),
                dtype=torch.uint8,
                device=dev,
            )
            tail_ks = torch.full(
                (B * tail_pages, PAGE, HKV, dqk // 16),
                0x38,
                dtype=torch.uint8,
                device=dev,
            )
            tail_vs = torch.full(
                (B * tail_pages, PAGE, HKV, dvo // 16),
                0x38,
                dtype=torch.uint8,
                device=dev,
            )

        # Independent FP32 reference
        k_fp32 = _dequant_nvfp4_fp32(k_cache, k_scales)
        v_fp32 = _dequant_nvfp4_fp32(v_cache, v_scales)
        tk_fp32 = _dequant_nvfp4_fp32(tail_k, tail_ks) if tail_k is not None else None
        tv_fp32 = _dequant_nvfp4_fp32(tail_v, tail_vs) if tail_v is not None else None
        ref = torch.empty((T, HQ, dvo), dtype=torch.float32, device=dev)
        scale = 1.0 / math.sqrt(dqk)
        for b in range(B):
            k_seq = k_fp32[page_table[b]].reshape(-1, HKV, dqk)
            v_seq = v_fp32[page_table[b]].reshape(-1, HKV, dvo)
            if tk_fp32 is not None:
                t0 = b * tail_pages
                k_seq = torch.cat(
                    [k_seq[:L], tk_fp32[t0 : t0 + tail_pages].reshape(-1, HKV, dqk)],
                    dim=0,
                )
                v_seq = torch.cat(
                    [v_seq[:L], tv_fp32[t0 : t0 + tail_pages].reshape(-1, HKV, dvo)],
                    dim=0,
                )
            k_seq = k_seq[:eff_len]
            v_seq = v_seq[:eff_len]
            for qi in range(Q):
                k_lim = eff_len - Q + 1 + qi
                for h in range(HQ):
                    kv_h = h // GROUP
                    qv = q[b * Q + qi, h].to(torch.float32)
                    logits = (k_seq[:k_lim, kv_h] @ qv) * scale
                    probs = torch.softmax(logits, dim=0)
                    ref[b * Q + qi, h] = probs @ v_seq[:k_lim, kv_h]
        ref_bf16 = ref.to(torch.bfloat16)

        with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"pdec_nvfp4_ef_{name}",
                        prepare_call=lambda s: PreparedCall(run=lambda: None),
                    ),
                )
            )
            scratch = [
                torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in plan.scratch_specs()
            ]
            out_eager = torch.full(
                (T, HQ, dvo), float("nan"), dtype=torch.bfloat16, device=dev
            )
            bind_kwargs = dict(
                scratch=scratch,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu,
                k_scales=k_scales,
                v_scales=v_scales,
                output=out_eager,
            )
            if tail_pages > 0:
                bind_kwargs.update(
                    tail_k_cache=tail_k,
                    tail_v_cache=tail_v,
                    tail_k_scales=tail_ks,
                    tail_v_scales=tail_vs,
                )
            binding = paged_decode.bind(plan, **bind_kwargs)
            paged_decode.run(binding)
            torch.cuda.synchronize()
            assert torch.isfinite(out_eager).all()
            torch.testing.assert_close(out_eager, ref_bf16, rtol=3e-2, atol=3e-2)

            out_graph = torch.full(
                (T, HQ, dvo), float("nan"), dtype=torch.bfloat16, device=dev
            )
            bind_kwargs["output"] = out_graph
            bind_graph = paged_decode.bind(plan, **bind_kwargs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                paged_decode.run(bind_graph)
            out_graph.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_graph, out_eager)
