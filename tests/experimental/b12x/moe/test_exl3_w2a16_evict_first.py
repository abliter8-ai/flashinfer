"""Contract, SASS, and GPU parity tests for L1::no_allocate L2::evict_first
weight streaming in Exl3W2A16DecodeFC1Kernel16W and Exl3W2A16DecodeFC2Kernel16W.
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
import pathlib
import subprocess

import pytest

_KERNELS_DIR = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "moe"
    / "_shared"
    / "kernels"
)
_W2A16_PATH = _KERNELS_DIR / "exl3_w2a16_moe.py"
_LAUNCH_PATH = _KERNELS_DIR / "exl3_roofline_launch.py"


def _find_method(tree: ast.AST, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"{class_name}.{method_name} not found")


def _calls_by_name(node: ast.AST, func_name: str) -> list[ast.Call]:
    found: list[ast.Call] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and (
            (isinstance(sub.func, ast.Name) and sub.func.id == func_name)
            or (isinstance(sub.func, ast.Attribute) and sub.func.attr == func_name)
        ):
            found.append(sub)
    return found


def test_exl3_w2a16_decode_evict_first_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _W2A16_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_W2A16_PATH))

    expected_loads = {
        "Exl3W2A16DecodeFC1Kernel16W": 8,
        "Exl3W2A16DecodeFC2Kernel16W": 4,
    }
    for cls_name, count in expected_loads.items():
        kernel_fn = _find_method(tree, cls_name, "kernel")
        # Policy creation is hoisted once per CTA at top level, outside any loop.
        top_level_policy_calls = [
            call
            for stmt in kernel_fn.body
            if not isinstance(stmt, (ast.For, ast.While))
            for call in _calls_by_name(stmt, "create_l2_evict_first_policy")
        ]
        all_policy_calls = _calls_by_name(kernel_fn, "create_l2_evict_first_policy")
        assert len(top_level_policy_calls) == 1, f"{cls_name}.kernel policy not hoisted"
        assert len(all_policy_calls) == 1

        load_calls = _calls_by_name(kernel_fn, "_load_trellis_k32_raw_u32")
        assert len(load_calls) == count, (
            f"{cls_name}.kernel expected {count} weight loads, got {len(load_calls)}"
        )
        for call in load_calls:
            has_pos_policy = len(call.args) >= 5
            has_kw_policy = any(k.arg == "l2_policy" for k in call.keywords)
            assert has_pos_policy or has_kw_policy, (
                f"{cls_name}.kernel missing l2_policy on weight load"
            )
            if has_pos_policy:
                assert isinstance(call.args[4], ast.Name)
                assert call.args[4].id == "l2_policy"

    # Prefill kernels intentionally stay default-cached for multi-M-tile L1/L2 reuse.
    for cls_name in ("Exl3W2A16PrefillFC1Kernel16W", "Exl3W2A16PrefillFC2Kernel16W"):
        kernel_fn = _find_method(tree, cls_name, "kernel")
        assert _calls_by_name(kernel_fn, "create_l2_evict_first_policy") == []

    # Launch helper bumps both decode KernelCompileSpec versions to 6.
    launch_src = _LAUNCH_PATH.read_text(encoding="utf-8")
    assert (
        launch_src.count(
            'tag, 6, ("H", H), ("I", I), ("E", E), ("topk", K), ("bits", bits)'
        )
        == 2
    )


def test_exl3_w2a16_decode_compile_specs_bumped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all four decode KernelCompileSpecs report version 6."""
    pytest.importorskip("cutlass")
    torch = pytest.importorskip("torch")
    from b12x.moe._shared.kernels import exl3_roofline_launch as erl

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(erl, "get_active_sm_count", lambda _device, **_kw: 48)
    monkeypatch.setattr(erl, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        erl,
        "b12x_compile",
        lambda *args, **kwargs: ("compiled", kwargs["compile_spec"]),
    )
    monkeypatch.setattr(
        erl,
        "compile_w4a16_route_pack_launches",
        lambda **kwargs: ("route_pack", kwargs["tokens"], kwargs["block_size"]),
    )

    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=32,
        hidden_size=512,
        intermediate_size=256,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="w2a16",
        device=torch.device("cuda", 0),
    )
    for attr, expected_id in (
        ("c_dec_fc1_m1", "exl3.w2a16_dec16w_fc1_m1"),
        ("c_dec_fc1_fused", "exl3.w2a16_dec16w_fc1_fused"),
        ("c_dec_fc2_m1", "exl3.w2a16_dec16w_fc2_m1_n512_f32"),
        ("c_dec_fc2_pk", "exl3.w2a16_dec16w_fc2_pk_n512_bf16"),
    ):
        spec = getattr(launches, attr)[1]
        assert spec.kernel_id == expected_id
        assert spec.version == 6


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_exl3_w2a16_decode_evict_first_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify STACK:0, LDG.E.NA.CONSTANT cache-policy SASS, and eager/CUDA-graph
    execution on both direct M=1 and packed M=8 EXL3 W2A16 decode paths.
    """
    torch = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.quant.lut_e4m3 import lut_e4m3_direct_table
    from b12x.moe._shared.kernels import exl3_roofline_launch as erl
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    try:
        H, I, E, K, bits, cap_m = 512, 256, 8, 2, 2, 16
        launches = erl.compile_exl3_roofline_launches(
            capacity_tokens=cap_m,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=K,
            trellis_bits=bits,
            prefill_mode="w2a16",
            device=device,
        )
        max_slots, max_blks, _, inter_words = erl.exl3_roofline_scratch_geometry(
            capacity_tokens=cap_m,
            top_k=K,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            prefill_mode="w2a16",
        )

        # Verify STACK:0 and LDG.E.NA.CONSTANT ... desc[UR on all 4 decode cubins.
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) >= 4
        na_cubins = 0
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                if "LDG.E.NA.CONSTANT" in sass and "desc[UR" in sass:
                    assert "LDG.E.CONSTANT" not in sass, (
                        f"Uncached LDG.E.CONSTANT left in {obj.name}"
                    )
                    na_cubins += 1
        assert na_cubins == 4, f"Expected 4 decode NA cubins, found {na_cubins}"

        # Exercise M=1 (direct_m1) and M=8 (packed fused) eager + CUDA-graph replay.
        g = torch.Generator(device=device).manual_seed(23)
        w13_numel = 2 * E * (H // 16) * (I // 16) * (8 * bits)
        w2_numel = E * (I // 16) * (H // 16) * (8 * bits)
        w13_u32 = torch.randint(
            0, 2**31 - 1, (w13_numel,), generator=g, dtype=torch.int32, device=device
        ).view(torch.uint32)
        w2_u32 = torch.randint(
            0, 2**31 - 1, (w2_numel,), generator=g, dtype=torch.int32, device=device
        ).view(torch.uint32)
        rot_f16 = (
            torch.randint(
                0, 2, (E * 3 * I,), generator=g, device=device, dtype=torch.int16
            )
            * 2
            - 1
        ).to(torch.float16) * 0.25
        sign_patterns = torch.randint(
            0, 8, (E,), generator=g, device=device, dtype=torch.uint8
        )
        sign_table = (
            torch.randint(
                0, 2, (8 * 3 * I,), generator=g, device=device, dtype=torch.int16
            )
            * 2
            - 1
        ).to(torch.float16)
        gate_suh = (
            torch.randint(0, 2, (H,), generator=g, device=device, dtype=torch.int16) * 2
            - 1
        ).to(torch.float16)
        down_svh = (
            torch.randint(0, 2, (H,), generator=g, device=device, dtype=torch.int16) * 2
            - 1
        ).to(torch.float16)

        buffers = erl.Exl3RooflineBuffers(
            x_rot_f16=torch.empty((cap_m, H), dtype=torch.float16, device=device),
            a_scales=torch.empty((cap_m, H // 32), dtype=torch.uint8, device=device),
            intermediate_u32=torch.empty(
                (inter_words,), dtype=torch.uint32, device=device
            ),
            fc1_accum_f32=torch.empty(
                (32 * K * 2 * I,), dtype=torch.float32, device=device
            ),
            y_rot_bf16=torch.empty((cap_m, H), dtype=torch.bfloat16, device=device),
            packed_route_indices=torch.empty(
                (max_slots,), dtype=torch.int32, device=device
            ),
            block_expert_ids=torch.empty((max_blks,), dtype=torch.int32, device=device),
            packed_route_count=torch.empty((1,), dtype=torch.int32, device=device),
            expert_offsets=torch.empty((E + 1,), dtype=torch.int32, device=device),
            expert_counts=torch.empty((E,), dtype=torch.int32, device=device),
            w13_u32=w13_u32,
            w2_u32=w2_u32,
            direct_lut=lut_e4m3_direct_table(device),
            rot_f16=rot_f16,
            rot_u16=rot_f16.view(torch.uint16),
            sign_patterns=sign_patterns,
            sign_table=sign_table,
            gate_suh=gate_suh,
            down_svh=down_svh,
            packed_rot=0,
        )

        for m in (1, 8):
            a = (
                torch.randn((m, H), generator=g, dtype=torch.bfloat16, device=device)
                * 0.1
            )
            topk_ids = (
                (
                    torch.arange(m, device=device).unsqueeze(1) * 3
                    + torch.arange(K, device=device).unsqueeze(0)
                )
                % E
            ).to(torch.int32)
            topk_weights = torch.full(
                (m, K), 1.0 / K, dtype=torch.float32, device=device
            )
            out = torch.full((m, H), float("nan"), dtype=torch.bfloat16, device=device)

            erl.run_exl3_roofline_moe(
                a=a,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                launches=launches,
                buffers=buffers,
            )
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            assert out.abs().sum().item() > 0
            eager_out = out.clone()

            graph = torch.cuda.CUDAGraph()
            out.fill_(float("nan"))
            with torch.cuda.graph(graph):
                erl.run_exl3_roofline_moe(
                    a=a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    output=out,
                    launches=launches,
                    buffers=buffers,
                )
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()
            # Scatter adds may reorder atomics across warps/CTAs within BF16 ULP.
            cos = torch.nn.functional.cosine_similarity(
                eager_out.float().reshape(1, -1), out.float().reshape(1, -1)
            ).item()
            assert cos > 0.9999, f"m={m} CUDA-graph replay drift: cos={cos}"
            assert torch.allclose(out.float(), eager_out.float(), atol=5e-2, rtol=2e-2)
    finally:
        b12x_comp.clear_compile_cache()
