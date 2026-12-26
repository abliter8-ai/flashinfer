"""Contract and GB10/SM12x GPU verification for L2::evict_first on P8 trellis weights and SFB scales."""

from __future__ import annotations

import ast
import contextlib
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

_REPO_ROOT = Path(__file__).resolve().parents[4]
_P8_DIR = _REPO_ROOT / "flashinfer" / "experimental" / "b12x" / "moe" / "_shared" / "p8"
_KERNELS_DIR = _P8_DIR / "kernels"


def test_p8_native_compile_version_bumped():
    """Verify P8_NATIVE_COMPILE_VERSION is bumped past 50."""
    tree = ast.parse((_P8_DIR / "p8_native_kernel.py").read_text(encoding="utf-8"))
    ver = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "P8_NATIVE_COMPILE_VERSION"
                ):
                    ver = ast.literal_eval(node.value)
    assert isinstance(ver, int) and ver >= 51


@pytest.mark.parametrize(
    "filename",
    [
        "route_hoist_k5.py",
        "route_hoist_fc1.py",
        "row_alias376_fc1.py",
        "p8_narrow_fc1.py",
    ],
)
def test_fc1_owned_trellis_and_sfb_staging_uses_evict_first(filename: str):
    """Every _stage_owned_trellis_b and _stage_owned_sfb must use cp_async4_shared_global_l2hint."""
    tree = ast.parse((_KERNELS_DIR / filename).read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_stage_owned_trellis_b",
            "_stage_owned_sfb",
        }:
            found.add(node.name)
            unhinted = 0
            hinted = 0
            creates_policy = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if sub.func.id == "cp_async4_shared_global":
                        unhinted += 1
                    elif sub.func.id == "cp_async4_shared_global_l2hint":
                        hinted += 1
                    elif sub.func.id == "create_l2_evict_first_policy":
                        creates_policy = True
            assert unhinted == 0, f"{filename}:{node.name} still has unhinted cp_async4"
            assert hinted >= 1, f"{filename}:{node.name} missing l2hint cp_async4"
            assert creates_policy, f"{filename}:{node.name} missing evict_first policy"
    assert found == {"_stage_owned_trellis_b", "_stage_owned_sfb"}


@pytest.mark.parametrize(
    ("filename", "expected_down_sfb_sites"),
    [
        ("fc2_k5_funnel.py", 1),
        ("p8_small_m.py", 1),
        ("grouped_fc2_grid376.py", 5),
    ],
)
def test_fc2_down_sfb_staging_uses_evict_first_and_keeps_activations_unhinted(
    filename: str, expected_down_sfb_sites: int
):
    """Every down_sfb_rp cp.async load must use l2hint while activation loads stay unhinted."""
    tree = ast.parse((_KERNELS_DIR / filename).read_text(encoding="utf-8"))
    sfb_hinted = 0
    sfb_unhinted = 0
    act_hinted = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {
                "cp_async4_shared_global",
                "cp_async4_shared_global_l2hint",
            }:
                # Inspect tensor argument inside get_ptr_as_int64(tensor, ...)
                src_arg = node.args[1] if len(node.args) >= 2 else None
                tensor_name = None
                if (
                    isinstance(src_arg, ast.Call)
                    and isinstance(src_arg.func, ast.Name)
                    and src_arg.func.id == "get_ptr_as_int64"
                    and src_arg.args
                    and isinstance(src_arg.args[0], ast.Name)
                ):
                    tensor_name = src_arg.args[0].id
                if tensor_name == "down_sfb_rp":
                    if node.func.id == "cp_async4_shared_global_l2hint":
                        sfb_hinted += 1
                    else:
                        sfb_unhinted += 1
                elif tensor_name in {"intermediate_u32", "packed_a_u32"}:
                    if node.func.id == "cp_async4_shared_global_l2hint":
                        act_hinted += 1
    assert sfb_unhinted == 0
    assert sfb_hinted == expected_down_sfb_sites
    assert act_hinted == 0


@pytest.mark.parametrize(
    ("M", "arm", "sm_limit"),
    [
        (1, "auto", None),
        (4, "auto", None),
        (8, "auto", None),
        (8, "grouped", None),
        (16, "auto", None),
        (32, "auto", None),
        (4, "auto", 40),
    ],
    ids=[
        "m1_auto",
        "m4_auto",
        "m8_auto",
        "m8_grouped",
        "m16_auto",
        "m32_auto",
        "m4_auto_40sm",
    ],
)
def test_p8_non_csf_sfb_evict_first_gpu_parity_and_cudagraph(
    M: int, arm: str, sm_limit: int | None
):
    """Verify P8 non-CSF E4M3 numerical stability and CUDAGraph replay across M=1..32 and 40 SMs."""
    require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8LaunchConfig,
        P8NativeTPMoE,
        P8RuntimeOptions,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_limit is not None and sm_count < sm_limit:
        pytest.skip(f"device has fewer than {sm_limit} SMs")

    dev = torch.device("cuda:0")
    ctx = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with ctx:
        torch.manual_seed(77)
        experts, hidden, intermediate, topk = 64, 2048, 512, 8
        rates = ("k2", "p25", "k3", "k4")
        tensors, metadata = _build_per_expert_csf_sidecar(
            experts=experts,
            hidden=hidden,
            intermediate=intermediate,
            rates_order=rates,
            alphabet="e4m3",
        )
        opts = P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=False,
        )
        rt = P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            device=dev,
            tp_rank=0,
            world_size=2,
            layer=0,
            topk=topk,
            hidden=hidden,
            intermediate=intermediate,
            options=opts,
        )
        cfg = P8LaunchConfig(arm=arm)
        progs = compile_p8_programs(rt.launch_spec(cfg), M, 0)
        rt.install_compiled_programs(progs, M, cfg)
        (sp,) = rt.scratch_specs(dev, M, cfg)
        scratch = torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev)

        torch.manual_seed(900 + M)
        x = torch.randn(M, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = (
            torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(M)])
            .to(torch.int32)
            .contiguous()
        )
        w = torch.softmax(
            torch.randn(M, topk, device=dev, dtype=torch.float32), dim=-1
        ).contiguous()

        out_eager = torch.full_like(x, float("nan"))
        rt(x, w, ids, out_eager, scratch=scratch, config=cfg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()
        assert out_eager.abs().max().item() > 0.0

        # CUDAGraph capture + replay with poisoned output buffer and mutated inputs
        gx, gw, gids = x.clone(), w.clone(), ids.clone()
        gout = torch.full_like(x, float("nan"))
        gscr = torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
        stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(stream):
            rt(gx, gw, gids, gout, scratch=gscr, config=cfg)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            rt(gx, gw, gids, gout, scratch=gscr, config=cfg)
        stream.synchronize()

        torch.manual_seed(1900 + M)
        x2 = torch.randn(M, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids2 = (
            torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(M)])
            .to(torch.int32)
            .contiguous()
        )
        w2 = torch.softmax(
            torch.randn(M, topk, device=dev, dtype=torch.float32), dim=-1
        ).contiguous()
        gx.copy_(x2)
        gids.copy_(ids2)
        gw.copy_(w2)
        gout.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        ref_out = torch.full_like(x2, float("nan"))
        rt(x2, w2, ids2, ref_out, scratch=scratch, config=cfg)
        torch.cuda.synchronize()
        assert torch.isfinite(gout).all()
        assert torch.equal(gout.view(torch.int16), ref_out.view(torch.int16))
