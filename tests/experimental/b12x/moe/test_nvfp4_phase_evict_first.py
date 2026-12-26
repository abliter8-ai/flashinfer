"""Contract, SASS, and GPU parity tests for per-expert L2::evict_first streaming
in Nvfp4MaterializedPhase1Kernel, Nvfp4MaterializedPhase2Kernel, and _nrv2_helpers.
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess

import pytest

_ROOT = (
    pathlib.Path(__file__).resolve().parents[4] / "flashinfer" / "experimental" / "b12x"
)
_KERNELS_DIR = _ROOT / "moe" / "_shared" / "kernels"
_P1_PATH = _KERNELS_DIR / "nvfp4_phase1.py"
_P2_PATH = _KERNELS_DIR / "nvfp4_phase2.py"
_NRV2_PATH = _KERNELS_DIR / "_nrv2_helpers.py"
_CSF_BLOCKS_PATH = _ROOT / "_lib" / "quant" / "csf_blocks.py"


def _func_node(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _call_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Name):
                names.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                names.add(fn.attr)
    return names


def test_nvfp4_phase_evict_first_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    nrv2_src = _NRV2_PATH.read_text(encoding="utf-8")
    nrv2_tree = ast.parse(nrv2_src, filename=str(_NRV2_PATH))

    pol_src = (
        ast.get_source_segment(
            nrv2_src, _func_node(nrv2_tree, "select_weight_l2_policy")
        )
        or ""
    )
    assert "createpolicy.fractional.L2::evict_first.b64 ef, 1.0;" in pol_src
    assert "createpolicy.fractional.L2::evict_normal.b64 en, 1.0;" in pol_src
    assert "selp.b64 $0, ef, en, p;" in pol_src
    assert "has_side_effects=False" in pol_src

    u8_src = (
        ast.get_source_segment(
            nrv2_src, _func_node(nrv2_tree, "ld_global_nc_l2_hint_u8")
        )
        or ""
    )
    u16_src = (
        ast.get_source_segment(
            nrv2_src, _func_node(nrv2_tree, "ld_global_nc_l2_hint_u16")
        )
        or ""
    )
    assert "ld.global.nc.L2::cache_hint.u8" in u8_src
    assert '"=r,l,l"' in u8_src
    assert '"=c' not in u8_src
    assert "L1::no_allocate" not in u8_src
    assert "has_side_effects=True" in u8_src
    assert "ld.global.nc.L2::cache_hint.u16" in u16_src
    assert "L1::no_allocate" not in u16_src
    assert "has_side_effects=True" in u16_src

    pred_src = (
        ast.get_source_segment(
            nrv2_src, _func_node(nrv2_tree, "_cp_async4_shared_global_pred_l2hint")
        )
        or ""
    )
    assert "0x000fffff" in pred_src
    assert "cp.async.cg.shared.global.L2::cache_hint" in pred_src
    nrv2_stage_calls = _call_names(_func_node(nrv2_tree, "stage_nrv2_seed_block"))
    assert "_cp_async4_shared_global_pred_l2hint" in nrv2_stage_calls
    assert "cp_async_u32_shared_global_l2hint" in nrv2_stage_calls
    assert "cp_async4_shared_global_pred" not in nrv2_stage_calls
    assert "cp_async_u32_shared_global" not in nrv2_stage_calls

    csf_src = _CSF_BLOCKS_PATH.read_text(encoding="utf-8")
    csf_tree = ast.parse(csf_src, filename=str(_CSF_BLOCKS_PATH))
    csf_bounds_src = (
        ast.get_source_segment(csf_src, _func_node(csf_tree, "csf_group_bounds_nc"))
        or ""
    )
    assert "cache_policy: Uint64 | None = None" in csf_bounds_src
    assert "cutlass.const_expr(cache_policy is None)" in csf_bounds_src

    for path in (_P1_PATH, _P2_PATH):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        stage_fn = _func_node(tree, "_stage_slice")
        stage_src = ast.get_source_segment(src, stage_fn) or ""
        calls = _call_names(stage_fn)
        # Activations stay default-cached while weights, SFB, and CSF scales use L2 hints.
        assert "cp_async4_shared_global" in calls
        assert "cp_async_u32_shared_global" in calls
        assert "cp_async4_shared_global_l2hint" in calls
        assert "cp_async_u32_shared_global_l2hint" in calls
        assert "ld_global_nc_l2_hint_u8" in calls
        assert "ld_global_nc_l2_hint_u16" in calls
        assert "ld_global_nc_u8" not in calls
        assert "ld_global_nc_u16" not in calls
        assert "cache_policy=weight_l2_policy" in stage_src

        # Both standard and direct-pool kernels compute exp_tiles and select
        # L2::evict_first iff the expert spans a single M-tile (<= tile_m rows).
        for kname in ("kernel", "kernel_direct_pool"):
            k_fn = _func_node(tree, kname)
            k_src = ast.get_source_segment(src, k_fn) or ""
            assert "select_weight_l2_policy" in _call_names(k_fn)
            assert "expert_tile_base[expert_idx + Int32(1)]" in k_src
            assert "expert_tile_base[expert_idx]" in k_src
            assert "(exp_tiles == Int32(1))" in k_src
            assert "(tile_valid_rows <= Int32(self.tile_m))" in k_src

    # Phase-2 must never import nvfp4_phase1 (source-closure isolation invariant).
    p2_src = _P2_PATH.read_text(encoding="utf-8")
    assert "nvfp4_phase1" not in p2_src


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


@pytest.mark.parametrize("nrv2", [False, True], ids=["dense", "nrv2"])
def test_nvfp4_phase_sass_and_zero_spill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, nrv2: bool
) -> None:
    """Verify compiled Phase-1 and Phase-2 cubins have STACK:0 and distinct L2 policy."""
    torch = _require_sm12x_gpu()
    import cutlass
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import Int32

    import b12x._lib.compiler as b12x_comp
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
    from b12x.moe._shared.kernels.nvfp4_phase1 import Nvfp4MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.nvfp4_phase2 import Nvfp4MaterializedPhase2Kernel
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    E, K, n, phys_tiles = 8, 2048, 1024, 8
    rows_cap = phys_tiles * 128
    inter_tiles = n // 128
    w1_n = n if nrv2 else 2 * n
    k4 = K // 64
    sfa_bytes = ((rows_cap + 127) // 128) * k4 * 512
    sfb13_bytes = E * (w1_n // 128) * k4 * 512
    sfb2_bytes = E * (K // 128) * (n // 64) * 512
    inter_words = rows_cap * inter_tiles * 16 + inter_tiles * rows_cap * 2

    def _fu32(shape):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Uint32, shape, assumed_align=16
        )

    def _fu8(shape):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8, shape, assumed_align=16
        )

    def _fi32(shape):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, shape, assumed_align=4
        )

    def _ff32(shape):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, shape, assumed_align=16
        )

    def _fbf16(shape):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, shape, assumed_align=16
        )

    sm_cnt = get_active_sm_count(torch.cuda.current_device())
    cache_dir = tmp_path / f"cache_nrv2_{int(nrv2)}"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    try:
        b12x_compile(
            Nvfp4MaterializedPhase1Kernel(
                source_tile_m=128,
                nrv2=nrv2,
                activation="relu2" if nrv2 else "silu",
            ),
            _fu32((rows_cap * (K // 8),)),
            _fu8((sfa_bytes,)),
            _fu32((E * w1_n * (K // 2) // 4,)),
            _fu8((sfb13_bytes,)),
            _fu32((inter_words,)),
            _fi32((rows_cap,)),
            _fi32((phys_tiles * inter_tiles,)),
            _fi32((phys_tiles * inter_tiles,)),
            _fi32((E + 1,)),
            _ff32((E,)),
            _ff32((E,)),
            Int32(K // 128),
            Int32(inter_tiles),
            Int32(w1_n // 128),
            Int32(sm_cnt),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "tests.nvfp4_phase_evict_first.p1", 1, (nrv2,)
            ),
        )
        b12x_compile(
            Nvfp4MaterializedPhase2Kernel(source_tile_m=128, nrv2=nrv2),
            _fu32((inter_words,)),
            _fu32((E * K * (n // 2) // 4,)),
            _fu8((sfb2_bytes,)),
            _fbf16((rows_cap, K)),
            _fi32((rows_cap,)),
            _ff32((rows_cap,)),
            _fi32((phys_tiles * inter_tiles,)),
            _fi32((phys_tiles * inter_tiles,)),
            _fi32((E + 1,)),
            _ff32((E,)),
            Int32(inter_tiles),
            Int32(K // 128),
            Int32(sm_cnt),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "tests.nvfp4_phase_evict_first.p2", 1, (nrv2,)
            ),
        )
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) >= 2
        cubin_count = 0
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_count += 1
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                assert "LDGSTS.E.BYPASS" in sass
                # Activation cp.async and policy-hinted weight/SFB cp.async use
                # distinct descriptors (URn or URZ).
                desc_urs = set(re.findall(r"LDGSTS\..*desc\[(UR(?:\d+|Z))\]", sass))
                assert len(desc_urs) >= 2, (
                    f"Expected >=2 distinct LDGSTS desc[UR] registers, got {desc_urs}"
                )
        assert cubin_count >= 2
    finally:
        b12x_comp.clear_compile_cache()


@pytest.mark.parametrize(
    "mode,m,E,top_k,seed",
    [
        ("single_m_half", 16, 8, 2, 7),
        ("multi_m_half", 192, 4, 2, 19),
        ("mixed_sparse_and_heavy", 128, 4, 2, 3),
    ],
)
def test_nvfp4_phase_dynamic_policy_gpu_parity_and_graph(
    mode: str, m: int, E: int, top_k: int, seed: int
) -> None:
    """Verify Phase-1 and Phase-2 numerical parity + CUDA-graph replay across
    single-M-half (evict_first), multi-M-half (evict_normal), and mixed batches.
    """
    torch = _require_sm12x_gpu()
    from b12x.moe._shared.kernels.reference import compare_to_reference
    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import (
        _allocate_intermediate,
        _bf16_output_bound,
        _build_domain,
        _compile_phase1,
        _compile_phase2,
        _launch_phase1,
        _launch_phase2,
    )

    K, n = 512, 256
    domain = _build_domain(E=E, K=K, n=n, m=m, top_k=top_k, seed=seed, tile_base=0)
    counts = torch.bincount(domain["topk_ids"].reshape(-1).long(), minlength=E)
    if mode == "single_m_half":
        assert int(counts.max().item()) <= 64
    elif mode == "multi_m_half":
        assert int(counts.min().item()) > 64
    else:
        assert int(counts.min().item()) <= 64 and int(counts.max().item()) > 64

    p1 = _compile_phase1(domain, spec_name=f"tests.nvfp4_phase_evict_first.p1.{mode}")
    p2 = _compile_phase2(domain, spec_name=f"tests.nvfp4_phase_evict_first.p2.{mode}")
    ones = torch.ones(E, dtype=torch.float32, device="cuda")
    bound = _bf16_output_bound(domain["oracle"])

    inter = _allocate_intermediate(domain)
    out = torch.zeros((m, K), dtype=torch.bfloat16, device="cuda")
    _launch_phase1(p1, domain, inter, ones, ones)
    _launch_phase2(p2, domain, inter, ones, out)
    torch.cuda.synchronize()
    assert out.abs().sum().item() > 0, "eager Phase-2 produced all zeros"
    metrics = compare_to_reference(out.float(), domain["oracle"])
    assert metrics.cos > 0.9999, metrics
    assert metrics.max_abs <= bound, (metrics, bound)
    assert metrics.rmse <= bound, (metrics, bound)

    inter_g = _allocate_intermediate(domain)
    out_g = torch.zeros((m, K), dtype=torch.bfloat16, device="cuda")
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        _launch_phase1(p1, domain, inter_g, ones, ones)
        _launch_phase2(p2, domain, inter_g, ones, out_g)
    torch.cuda.synchronize()

    inter_g.zero_()
    out_g.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _launch_phase1(p1, domain, inter_g, ones, ones)
        _launch_phase2(p2, domain, inter_g, ones, out_g)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(inter, inter_g)
    assert out_g.abs().sum().item() > 0, "CUDA-graph Phase-2 produced all zeros"
    metrics_g = compare_to_reference(out_g.float(), domain["oracle"])
    assert metrics_g.cos > 0.9999, metrics_g
    assert metrics_g.max_abs <= bound, (metrics_g, bound)
    assert metrics_g.rmse <= bound, (metrics_g, bound)
    assert (out_g.float() - out.float()).abs().max().item() <= bound
