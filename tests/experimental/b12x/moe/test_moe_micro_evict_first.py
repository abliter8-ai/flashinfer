"""CPU contract and SM12x GPU parity tests for M=1 L2 evict-first loads in micro/kernel.py."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import inspect
import os
from pathlib import Path
import re
import shutil
import subprocess
import textwrap

import pytest
import torch

from b12x._lib.compiler import KernelCompileSpec, _PACKAGE_ROOT, compile as b12x_compile
from b12x._lib.source_dependencies import callable_sources, source_dependencies
from b12x._lib.utils.device import current_cuda_stream, limit_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.geglu import MoEMicroKernelGeglu
from b12x.moe._shared.kernels.micro import kernel as micro_kernel
from b12x.moe._shared.kernels.relu2 import (
    MoEMicroKernelClampedRelu2,
    MoEMicroKernelRelu2,
)
from b12x.moe._shared.kernels.silu import MoEMicroKernelSilu, MoEMicroKernelSwiGLUOAI
from b12x.moe._shared.kernels.situ import MoEMicroKernelSitu
from b12x.moe._shared.kernels.w4a16.kernel import direct as w4a16_direct
from b12x.moe._shared.kernels.w4a16.kernel import direct_launch as w4a16_direct_launch
from b12x.testing.reference.helpers import require_b12x

_MICRO_KERNEL_PATH = Path(micro_kernel.__file__).resolve()
_DIRECT_LAUNCH_PATH = Path(w4a16_direct_launch.__file__).resolve()

_PTXAS_MIN_VERSION = (12, 9)
_PTXAS_RELEASE_RE = re.compile(r"release\s+(\d+)\.(\d+)")


def _parse_file_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _parse_object_ast(obj) -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(obj)))


def _inline_asm_calls(tree: ast.AST) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "inline_asm"
    ]


def _extract_ptx_template(obj) -> tuple[str, str, bool]:
    tree = _parse_object_ast(obj)
    calls = _inline_asm_calls(tree)
    assert len(calls) == 1
    call = calls[0]
    ptx = ast.literal_eval(call.args[2])
    constraints = ast.literal_eval(call.args[3])
    kw_nodes = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    has_side_effects = bool(ast.literal_eval(kw_nodes["has_side_effects"]))
    return ptx, constraints, has_side_effects


def _calls_by_name(node: ast.AST, func_name: str) -> list[ast.Call]:
    found: list[ast.Call] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and (
            (isinstance(sub.func, ast.Name) and sub.func.id == func_name)
            or (isinstance(sub.func, ast.Attribute) and sub.func.attr == func_name)
        ):
            found.append(sub)
    return found


def _method_node(cls, name: str) -> ast.FunctionDef:
    tree = _parse_object_ast(cls)
    cls_node = tree.body[0]
    assert isinstance(cls_node, ast.ClassDef)
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
    raise AssertionError(f"{cls.__name__}.{name} not found")


def _ptxas_version(ptxas_path: str) -> tuple[int, int]:
    res = subprocess.run(
        [ptxas_path, "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    match = _PTXAS_RELEASE_RE.search(res.stdout + "\n" + res.stderr)
    if match is None:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _find_ptxas(min_version: tuple[int, int] = _PTXAS_MIN_VERSION) -> str | None:
    candidates: list[str | None] = []
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / "ptxas"))
    candidates.extend(
        [
            shutil.which("ptxas"),
            "/usr/local/cuda/bin/ptxas",
            "/usr/local/cuda-13.0/bin/ptxas",
            "/usr/local/cuda-13.2/bin/ptxas",
        ]
    )
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen or not os.access(candidate, os.X_OK):
            continue
        seen.add(candidate)
        try:
            version = _ptxas_version(candidate)
        except (OSError, subprocess.CalledProcessError):
            continue
        if version >= min_version:
            return candidate
    return None


def test_l2_evict_first_ptx_helpers_preserve_l1_and_guard_side_effects() -> None:
    policy_ptx, policy_constraints, policy_side_effects = _extract_ptx_template(
        micro_kernel._l2_evict_first_policy
    )
    assert policy_ptx == "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;"
    assert policy_constraints == "=l"
    assert policy_side_effects is False

    expected_loads = {
        "_ld_global_nc_l2_hint_u32": (
            "ld.global.nc.L2::cache_hint.u32 $0, [$1], $2;",
            "=r,l,l",
        ),
        "_ld_global_nc_l2_hint_v2_u32": (
            "ld.global.nc.L2::cache_hint.v2.u32 {$0, $1}, [$2], $3;",
            "=r,=r,l,l",
        ),
        "_ld_global_nc_l2_hint_v4_u32": (
            "ld.global.nc.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
            "=r,=r,=r,=r,l,l",
        ),
    }
    for fn_name, (expected_ptx, expected_constraints) in expected_loads.items():
        fn = getattr(micro_kernel, fn_name)
        ptx, constraints, has_side_effects = _extract_ptx_template(fn)
        assert ptx == expected_ptx
        assert "L1::no_allocate" not in ptx
        assert constraints == expected_constraints
        # Bounds-guarded weight/scale loads must keep has_side_effects=True so
        # MLIR/LLVM cannot hoist loads past runtime guards.
        assert has_side_effects is True


def test_m1_policy_hoisted_once_and_all_weight_scale_loads_routed() -> None:
    tree = _parse_file_ast(_MICRO_KERNEL_PATH)
    cls_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MoEMicroKernelBackend"
    )

    kernel_fn = _method_node(micro_kernel.MoEMicroKernelBackend, "kernel")
    # Policy creation is hoisted once at top-level of kernel() inside a single
    # m_const == 1 constexpr guard ahead of phase-2/3 dispatch and all loops.
    top_level_policy_ifs = [
        (idx, stmt)
        for idx, stmt in enumerate(kernel_fn.body)
        if isinstance(stmt, ast.If) and _calls_by_name(stmt, "_l2_evict_first_policy")
    ]
    assert len(top_level_policy_ifs) == 1
    policy_idx, policy_if = top_level_policy_ifs[0]
    assert "self.m_const == 1" in ast.unparse(policy_if.test)
    phase_if_idx = next(
        idx
        for idx, stmt in enumerate(kernel_fn.body)
        if isinstance(stmt, ast.If) and "compile_time_phase" in ast.unparse(stmt.test)
    )
    assert policy_idx < phase_if_idx

    all_policy_calls = _calls_by_name(cls_node, "_l2_evict_first_policy")
    assert len(all_policy_calls) == 1

    # Plain ld_global_nc_* calls exist only inside the three _ld_nc_* dispatchers
    # (for the multi-token m_const != 1 path where tokens share experts in L2).
    for plain_nc, dispatcher in (
        ("ld_global_nc_u32", "_ld_nc_u32"),
        ("ld_global_nc_v2_u32", "_ld_nc_v2_u32"),
        ("ld_global_nc_v4_u32", "_ld_nc_v4_u32"),
    ):
        assert len(_calls_by_name(cls_node, plain_nc)) == 1
        disp_fn = _method_node(micro_kernel.MoEMicroKernelBackend, dispatcher)
        assert len(_calls_by_name(disp_fn, plain_nc)) == 1
        assert "self.m_const == 1" in ast.unparse(disp_fn)

    # Synchronization and coherent reduction loads remain untouched.
    assert len(_calls_by_name(cls_node, "ld_global_acquire_i32")) == 2
    assert len(_calls_by_name(cls_node, "ld_global_cg_f32")) == 1

    # All 44 weight and scale load sites route through _ld_nc_* with l2_policy.
    expected_counts = {
        "_ld_nc_u32": 26,
        "_ld_nc_v2_u32": 3,
        "_ld_nc_v4_u32": 15,
    }
    for helper_name, expected_count in expected_counts.items():
        calls = _calls_by_name(cls_node, helper_name)
        assert len(calls) == expected_count, (
            f"Expected {expected_count} calls to {helper_name}, found {len(calls)}"
        )
        for call in calls:
            assert len(call.args) == 2
            assert isinstance(call.args[1], ast.Name)
            assert call.args[1].id == "l2_policy"


def test_compile_spec_version_cache_key_and_source_closures() -> None:
    dl_tree = _parse_file_ast(_DIRECT_LAUNCH_PATH)
    fact_versions: dict[str, list[int]] = {
        "moe.w4a16.small_m_direct": [],
        "moe.w4a16.fc2_direct": [],
    }
    for node in ast.walk(dl_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_facts"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in fact_versions
            and isinstance(node.args[1], ast.Constant)
        ):
            fact_versions[node.args[0].value].append(node.args[1].value)
    assert fact_versions == {
        "moe.w4a16.small_m_direct": [4],
        "moe.w4a16.fc2_direct": [5],
    }

    # __cache_key__ tags M=1 evict-first codegen distinctly from M>=2 default
    # while keeping the trailing native_packed_m1_balanced_fc1_v1 marker intact.
    k_m1 = MoEMicroKernelSilu(
        sf_vec_size=16, mma_tiler_mn=(64, 128), output_tile_count_n=1
    )
    k_m1.m_const = 1
    k_m4 = MoEMicroKernelSilu(
        sf_vec_size=16, mma_tiler_mn=(64, 128), output_tile_count_n=1
    )
    k_m4.m_const = 0
    assert "m1_l2_evict_first_v1" in k_m1.__cache_key__
    assert "nc_default" in k_m4.__cache_key__
    assert k_m1.__cache_key__ != k_m4.__cache_key__

    k_nrv2 = micro_kernel.MoEMicroKernelBackend(
        sf_vec_size=16,
        mma_tiler_mn=(64, 128),
        output_tile_count_n=1,
        activation="relu2",
        single_token=True,
        share_input_across_experts=True,
        weight_layout="nrv2",
        _native_packed_m1=True,
    )
    k_nrv2.m_const = 1
    assert k_nrv2.__cache_key__[-1] == "native_packed_m1_balanced_fc1_v1"

    # Source dependency closures include micro/kernel.py for every subclass so
    # integration.tp_moe.micro_direct and w4a16 direct caches invalidate automatically.
    deps = source_dependencies(_PACKAGE_ROOT)
    instances = (
        MoEMicroKernelSilu(16, (64, 128), 1),
        MoEMicroKernelSwiGLUOAI(16, (64, 128), 1),
        MoEMicroKernelRelu2(16, (64, 128), 1),
        MoEMicroKernelClampedRelu2(16, (64, 128), 1, relu2_clamp_scale=1.0),
        MoEMicroKernelGeglu(16, (64, 128), 1),
        MoEMicroKernelSitu(
            16, (64, 128), 1, weight_layout="trellis_t256", trellis_bits=3
        ),
        w4a16_direct.MoEMicroKernelW4A16SmallMDirect(
            activation="silu",
            fast_math=False,
            share_input_across_experts=False,
            share_expert_scales=False,
            single_token=False,
        ),
    )
    for inst in instances:
        mod, path = callable_sources(inst, _PACKAGE_ROOT)[0]
        closure = {m for m, _ in deps.closure(mod, path)}
        assert "b12x.moe._shared.kernels.micro.kernel" in closure


def test_find_ptxas_requires_cuda_12_9_or_newer(monkeypatch, tmp_path: Path) -> None:
    old_bin = tmp_path / "cuda-12.8" / "bin" / "ptxas"
    new_bin = tmp_path / "cuda-12.9" / "bin" / "ptxas"
    for path in (old_bin, new_bin):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)

    versions = {
        str(old_bin): "Cuda compilation tools, release 12.8, V12.8.93\n",
        str(new_bin): "Cuda compilation tools, release 12.9, V12.9.41\n",
    }

    def fake_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=versions[cmd[0]], stderr="")

    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda-12.8"))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: str(new_bin))
    monkeypatch.setattr(os, "access", lambda p, _m: str(p) in versions)
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert _find_ptxas() == str(new_bin)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert _find_ptxas() is None


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_l2_evict_first_ptx_assembles_cleanly_for_sm12x(
    tmp_path: Path, arch: str
) -> None:
    ptxas = _find_ptxas()
    if ptxas is None:
        pytest.skip("ptxas >= 12.9 not available in CPU environment")
    ptx_file = tmp_path / f"micro_l2_evict_first_{arch}.ptx"
    ptx_file.write_text(
        f"""
.version 8.8
.target {arch}
.address_size 64
.visible .entry micro_l2_evict_first_smoke(.param .u64 src, .param .u64 dst) {{
    .reg .b64 %rd<4>;
    .reg .b32 %r<8>;
    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    createpolicy.fractional.L2::evict_first.b64 %rd3, 1.0;

    ld.global.nc.L2::cache_hint.u32 %r0, [%rd1], %rd3;
    ld.global.nc.L2::cache_hint.v2.u32 {{%r1, %r2}}, [%rd1+8], %rd3;
    ld.global.nc.L2::cache_hint.v4.u32 {{%r3, %r4, %r5, %r6}}, [%rd1+16], %rd3;

    add.u32 %r7, %r0, %r1;
    add.u32 %r7, %r7, %r2;
    add.u32 %r7, %r7, %r3;
    add.u32 %r7, %r7, %r4;
    add.u32 %r7, %r7, %r5;
    add.u32 %r7, %r7, %r6;
    st.global.u32 [%rd2], %r7;
    ret;
}}
"""
    )
    res = subprocess.run(
        [ptxas, f"-arch={arch}", str(ptx_file), "-o", str(tmp_path / f"{arch}.cubin")],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "mode_name,kwargs",
    [
        (
            "nvfp4_silu",
            dict(
                activation="silu",
                single_token=True,
                share_input_across_experts=True,
            ),
        ),
        (
            "mxfp4_a8mx_packed",
            dict(
                activation="silu",
                single_token=True,
                a8_mx_mode=True,
                scale_format="e8m0_k32",
                e8m0_scale_layout="packed",
            ),
        ),
        (
            "mxfp4_a8mx_logical",
            dict(
                activation="silu",
                single_token=True,
                a8_mx_mode=True,
                scale_format="e8m0_k32",
                e8m0_scale_layout="logical",
            ),
        ),
        (
            "w4a16_modelopt",
            dict(
                activation="silu",
                single_token=True,
                w4a16_mode=True,
                e4m3_scale_layout="modelopt",
            ),
        ),
    ],
)
@pytest.mark.parametrize("sm_cap", [None, 40])
def test_micro_m1_evict_first_graph_replay_and_sm_cap_parity(
    mode_name: str, kwargs: dict, sm_cap: int | None
) -> None:
    """Verify M=1 L2 evict-first loads preserve finite, bit-exact CUDAGraph outputs."""
    require_b12x()
    import cutlass
    import cutlass.cute as cute

    device = torch.device("cuda")
    m, k, n, topk, num_experts = 1, 2048, 768, 4, 16
    ctx = limit_active_sm_count(sm_cap) if sm_cap is not None else nullcontext()
    with ctx:
        kernel = micro_kernel.MoEMicroKernelBackend(
            sf_vec_size=16, mma_tiler_mn=(64, 128), output_tile_count_n=1, **kwargs
        )
        kernel.configure(m, k, n, topk, num_experts, device=device)
        assert kernel.m_const == 1

        def dummy(dt):
            return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16)

        barrier_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (1,), assumed_align=4
        )
        compiled = b12x_compile(
            kernel,
            dummy(cutlass.BFloat16),
            dummy(cutlass.Uint8),
            dummy(cutlass.Uint8),
            dummy(cutlass.Float32),
            dummy(cutlass.Float32),
            dummy(cutlass.Float32),
            dummy(cutlass.Uint32),
            dummy(cutlass.Uint8),
            dummy(cutlass.Uint8),
            dummy(cutlass.Float32),
            dummy(cutlass.Int32),
            dummy(cutlass.Float32),
            dummy(cutlass.BFloat16),
            barrier_fake,
            barrier_fake,
            cutlass.Int32(num_experts),
            cutlass.Int32(1),
            cutlass.Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                f"test.micro_evict_first.{mode_name}",
                1,
                kernel.__cache_key__,
            ),
        )
        micro_kernel.attach_micro_cooperative_meta(compiled, kernel)

        g = torch.Generator(device=device).manual_seed(1234)
        two_n = 2 * n
        w1_sf_rows = ((two_n + 127) // 128) * 128
        w1_sf_cols = ((k // 16 + 3) // 4) * 4
        w2_sf_rows = ((k + 127) // 128) * 128
        w2_sf_cols = ((n // 16 + 3) // 4) * 4
        fc2_n_chunks = (n // 2 + 127) // 128
        inter_u32 = fc2_n_chunks * 128 * topk

        x = torch.randn((m, k), generator=g, dtype=torch.bfloat16, device=device) * 0.25
        w1 = torch.randint(
            0,
            128,
            (num_experts, two_n * (k // 2)),
            generator=g,
            dtype=torch.uint8,
            device=device,
        )
        w2 = torch.randint(
            0,
            128,
            (num_experts, k * (n // 2)),
            generator=g,
            dtype=torch.uint8,
            device=device,
        )
        sval = 0x7F if kwargs.get("scale_format") == "e8m0_k32" else 0x38
        w1s = torch.full(
            (
                num_experts,
                max(w1_sf_rows * w1_sf_cols, (k // 16) * ((two_n + 63) & ~63)),
            ),
            sval,
            dtype=torch.uint8,
            device=device,
        )
        w2s = torch.full(
            (num_experts, max(w2_sf_rows * w2_sf_cols, (n // 16) * ((k + 63) & ~63))),
            sval,
            dtype=torch.uint8,
            device=device,
        )
        w1a = torch.ones((num_experts,), dtype=torch.float32, device=device)
        w2a = torch.ones((num_experts,), dtype=torch.float32, device=device)
        a1 = torch.ones((num_experts,), dtype=torch.float32, device=device)
        a2 = torch.ones((num_experts,), dtype=torch.float32, device=device)
        inter = torch.zeros((m, inter_u32), dtype=torch.uint32, device=device)
        ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.int32, device=device)
        weights = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=device)
        b_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        b_ep = torch.zeros((1,), dtype=torch.int32, device=device)

        def run(out_buf: torch.Tensor) -> None:
            micro_kernel.MoEMicroKernelBackend.launch(
                compiled,
                x=x,
                w1_fp4=w1,
                w1_blockscale=w1s,
                w1_alphas=w1a,
                a1_gscale=a1,
                a2_gscale=a2,
                inter_fp32=inter,
                w2_fp4=w2,
                w2_blockscale=w2s,
                w2_alphas=w2a,
                topk_ids=ids,
                topk_weights=weights,
                out=out_buf,
                barrier_count=b_cnt,
                barrier_epoch=b_ep,
                m=m,
                grid_x=kernel.grid_x,
            )

        out_eager = torch.full(
            (m, k), float("nan"), dtype=torch.bfloat16, device=device
        )
        run(out_eager)
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()
        assert float(out_eager.float().abs().max().item()) > 0.0

        out_graph = torch.full(
            (m, k), float("nan"), dtype=torch.bfloat16, device=device
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(out_graph)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)
        graph.reset()
