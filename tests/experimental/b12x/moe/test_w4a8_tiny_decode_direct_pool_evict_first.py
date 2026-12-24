"""Tests for streaming L2::evict_first weights and scales in W4A8 direct-pool tiny decode."""

from __future__ import annotations

import ast
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

_KERNEL_PATH = (
    Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "moe"
    / "_shared"
    / "kernels"
    / "w4a8_tiny_decode_direct_pool.py"
)


def _find_func(
    tree: ast.AST, name: str, *, class_name: str | None = None
) -> ast.FunctionDef:
    container: ast.AST = tree
    if class_name is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                container = node
                break
        else:
            raise AssertionError(f"Class {class_name!r} not found in {_KERNEL_PATH}")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or _KERNEL_PATH}")


def _called_names(func: ast.FunctionDef) -> list[str]:
    names: list[str] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names


def test_direct_pool_streams_weights_and_scales_while_caching_activations():
    source = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    helper = _find_func(tree, "_ld_global_nc_l2_hint_u32")
    helper_src = ast.get_source_segment(source, helper) or ""
    assert "ld.global.nc.L2::cache_hint.u32" in helper_src
    assert "has_side_effects=True" in helper_src

    dot_fn = _find_func(
        tree,
        "_row_block_dot_k32_streaming",
        class_name="MoETinyDecodeDirectPoolBackend",
    )
    dot_calls = _called_names(dot_fn)
    assert "ld_global_nc_noalloc_evict_first_v4_u32" in dot_calls
    assert "ld_global_nc_v4_u32" not in dot_calls

    for kernel_name in ("kernel_phase1_dp", "kernel_phase2_dp"):
        fn = _find_func(tree, kernel_name, class_name="MoETinyDecodeDirectPoolBackend")
        calls = _called_names(fn)
        assert calls.count("create_l2_evict_first_policy") == 1, (
            f"{kernel_name} must hoist create_l2_evict_first_policy once"
        )
        assert calls.count("_ld_global_nc_l2_hint_u32") == 4, (
            f"{kernel_name} must stream all 4 E8M0 scale words with L2::cache_hint"
        )
        assert "_row_block_dot_k32_streaming" in calls
        assert "_row_block_dot_k32" not in calls
        assert "ld_global_nc_u32" not in calls

    p1_calls = _called_names(
        _find_func(
            tree, "kernel_phase1_dp", class_name="MoETinyDecodeDirectPoolBackend"
        )
    )
    assert "ld_global_nc_v2_u32" in p1_calls
    assert "ld_global_nc_v4_u32" in p1_calls


@pytest.mark.parametrize(
    ("activation", "relu2_clamp_scale", "use_pdl"),
    [("silu", None, False), ("silu", None, True), ("clamped_relu2", 7.0, True)],
)
def test_direct_pool_compiled_sass_emits_evict_first_weights_and_scales(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    activation: str,
    relu2_clamp_scale: float | None,
    use_pdl: bool,
):
    from b12x._lib.compiler import clear_compile_cache
    from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
        compile_w4a8_tiny_decode_direct_pool,
    )
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    clear_compile_cache()
    try:
        compile_w4a8_tiny_decode_direct_pool(
            m=1,
            k=4096,
            inter=1536,
            top_k=8,
            num_experts=256 if activation == "clamped_relu2" else 64,
            activation=activation,
            relu2_clamp_scale=relu2_clamp_scale,
            use_pdl=use_pdl,
        )
        objs = sorted(tmp_path.rglob("*.o"))
        assert len(objs) == 2, f"Expected 2 compiled phase objects, got {len(objs)}"
        seen_phases: set[str] = set()
        for obj in objs:
            cubins = _extract_em_cuda_cubins(obj)
            assert cubins, f"No EM_CUDA cubin in {obj}"
            for cubin in cubins:
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                    tf.write(cubin)
                    cubin_path = Path(tf.name)
                try:
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                        text=True,
                    )
                finally:
                    cubin_path.unlink(missing_ok=True)
                assert "STACK:0" in res, f"Unexpected stack usage:\n{res}"
                phase = "phase1" if "kernel_phase1_dp" in sass else "phase2"
                seen_phases.add(phase)
                min_loads = 16 if phase == "phase1" else 8
                na_weight_loads = [
                    line
                    for line in sass.splitlines()
                    if re.search(r"\bLDG\.E\.NA\.128\.CONSTANT\b", line)
                    and "desc[UR" in line
                ]
                ef_scale_loads = [
                    line
                    for line in sass.splitlines()
                    if re.search(r"\bLDG\.E\.CONSTANT\b", line) and "desc[UR" in line
                ]
                assert len(na_weight_loads) >= min_loads, (
                    f"{phase} expected >={min_loads} LDG.E.NA.128.CONSTANT desc[UR] weight loads, "
                    f"got {len(na_weight_loads)}"
                )
                assert len(ef_scale_loads) >= min_loads, (
                    f"{phase} expected >={min_loads} LDG.E.CONSTANT desc[UR] scale loads, "
                    f"got {len(ef_scale_loads)}"
                )
        assert seen_phases == {"phase1", "phase2"}
    finally:
        clear_compile_cache()


@pytest.mark.parametrize(
    ("activation", "relu2_scale", "weight_pack_name", "use_pdl"),
    [
        ("silu", None, "canonical_presplit", False),
        ("silu", None, "standard", True),
        ("clamped_relu2", 7.0, "canonical_presplit", True),
    ],
)
def test_direct_pool_streaming_cudagraph_and_dense_parity(
    activation: str,
    relu2_scale: float | None,
    weight_pack_name: str,
    use_pdl: bool,
):
    import torch

    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        W4A8_WEIGHT_PACK_STANDARD,
    )
    from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
        compile_w4a8_tiny_decode_direct_pool,
        launch_w4a8_tiny_decode_direct_pool,
        w4a8_tiny_decode_direct_pool_scratch_nbytes,
    )
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.test_w4a8_tiny_decode_direct_pool import (
        _make_w4a8_direct_pool_fixture,
        _run_dense_tiny_decode_reference,
    )

    require_b12x()
    device = torch.device("cuda")
    weight_pack = (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        if weight_pack_name == "canonical_presplit"
        else W4A8_WEIGHT_PACK_STANDARD
    )
    m, k, inter, top_k, num_experts = 2, 512, 256, 2, 6
    fx = _make_w4a8_direct_pool_fixture(
        device,
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation=activation,
        weight_pack=weight_pack,
        seed=2026 + int(use_pdl),
    )
    torch.manual_seed(91 + int(use_pdl))
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.1
    topk_ids = torch.tensor([[0, 3], [2, 5]], device=device, dtype=torch.int32)
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.7, 0.3]], device=device, dtype=torch.float32
    )
    active_count = torch.tensor([num_experts], device=device, dtype=torch.int32)
    gather_src_slots = torch.tensor(fx.slot_order, device=device, dtype=torch.int32)
    wait_comp_slots = torch.full((num_experts,), -1, device=device, dtype=torch.int32)

    ref_out = _run_dense_tiny_decode_reference(
        prepared=fx.prepared,
        x=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        activation=activation,
        swiglu_limit=None,
        relu2_clamp_scale=relu2_scale,
        weight_pack=weight_pack,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(ref_out).all()

    bundle = compile_w4a8_tiny_decode_direct_pool(
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        activation=activation,
        relu2_clamp_scale=relu2_scale,
        weight_pack=weight_pack,
        use_pdl=use_pdl,
    )
    scratch = torch.empty(
        w4a8_tiny_decode_direct_pool_scratch_nbytes(m, inter, top_k, activation),
        device=device,
        dtype=torch.uint8,
    )
    out_eager = torch.full((m, k), float("nan"), device=device, dtype=torch.bfloat16)
    out_graph = torch.full((m, k), float("nan"), device=device, dtype=torch.bfloat16)

    launch_w4a8_tiny_decode_direct_pool(
        bundle,
        x=x,
        device_pool=fx.device_pool,
        active_count=active_count,
        gather_src_slots=gather_src_slots,
        wait_comp_slots=wait_comp_slots,
        scratch=scratch,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        out=out_eager,
        slab_bytes=fx.slab_bytes,
        off_w1=fx.off_w1,
        off_w2=fx.off_w2,
        off_w1s=fx.off_w1s,
        off_w2s=fx.off_w2s,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_eager).all()
    torch.testing.assert_close(out_eager, ref_out, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_w4a8_tiny_decode_direct_pool(
            bundle,
            x=x,
            device_pool=fx.device_pool,
            active_count=active_count,
            gather_src_slots=gather_src_slots,
            wait_comp_slots=wait_comp_slots,
            scratch=scratch,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            out=out_graph,
            slab_bytes=fx.slab_bytes,
            off_w1=fx.off_w1,
            off_w2=fx.off_w2,
            off_w1s=fx.off_w1s,
            off_w2s=fx.off_w2s,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out_graph).all()
    torch.testing.assert_close(out_graph, ref_out, rtol=2e-2, atol=2e-2)
