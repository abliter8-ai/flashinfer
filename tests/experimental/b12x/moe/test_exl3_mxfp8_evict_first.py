"""CPU contract tests for streaming L2 evict-first weight loads in exl3_mxfp8_moe."""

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

from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy as shared_create_l2_evict_first_policy,
)
from b12x.moe._shared.kernels import exl3_mxfp8_moe as exl3_mx
from b12x.moe._shared.kernels import exl3_roofline_launch as erl


def _parse_object_ast(obj) -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(obj)))


def _inline_asm_calls(tree: ast.AST) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "inline_asm"
        ):
            calls.append(node)
    return calls


def _extract_ptx_template(obj) -> tuple[str, str, bool]:
    tree = _parse_object_ast(obj)
    calls = _inline_asm_calls(tree)
    assert len(calls) == 1
    call = calls[0]
    ptx = ast.literal_eval(call.args[2])
    constraints = ast.literal_eval(call.args[3])
    kw_nodes = {k.arg: k.value for k in call.keywords if k.arg is not None}
    has_side_effects = bool(ast.literal_eval(kw_nodes["has_side_effects"]))
    return ptx, constraints, has_side_effects


def test_streaming_u32_ptx_helper_uses_noalloc_l2_hint_and_has_side_effects() -> None:
    ptx, constraints, has_side_effects = _extract_ptx_template(
        exl3_mx._ld_global_nc_noalloc_l2_hint_u32
    )
    assert ptx == "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 $0, [$1], $2;"
    assert constraints == "=r,l,l"
    assert has_side_effects is True
    assert exl3_mx.create_l2_evict_first_policy is shared_create_l2_evict_first_policy


def _method_node(cls, name: str) -> ast.FunctionDef:
    tree = _parse_object_ast(cls)
    cls_node = tree.body[0]
    assert isinstance(cls_node, ast.ClassDef)
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
    raise AssertionError(f"{cls.__name__}.{name} not found")


def _calls_by_name(node: ast.AST, func_name: str) -> list[ast.Call]:
    found: list[ast.Call] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and (
            (isinstance(sub.func, ast.Name) and sub.func.id == func_name)
            or (isinstance(sub.func, ast.Attribute) and sub.func.attr == func_name)
        ):
            found.append(sub)
    return found


def test_exl3_mxfp8_kernels_hoist_evict_first_policy_and_pass_to_all_weight_loads() -> (
    None
):
    sig = inspect.signature(exl3_mx._load_trellis_k32_raw_u32)
    assert "l2_policy" in sig.parameters
    assert sig.parameters["l2_policy"].default is None

    for cls in (exl3_mx.Exl3MxFC1Kernel16W, exl3_mx.Exl3MxFC2Kernel16W):
        kernel_fn = _method_node(cls, "kernel")
        run_task_fn = _method_node(cls, "_run_task")

        # Policy creation is hoisted once per CTA in kernel(), outside any loop.
        top_level_policy_calls = [
            call
            for stmt in kernel_fn.body
            if not isinstance(stmt, (ast.For, ast.While))
            for call in _calls_by_name(stmt, "create_l2_evict_first_policy")
        ]
        all_policy_calls = _calls_by_name(kernel_fn, "create_l2_evict_first_policy")
        assert len(top_level_policy_calls) == 1
        assert len(all_policy_calls) == 1
        assert _calls_by_name(run_task_fn, "create_l2_evict_first_policy") == []

        # Every Trellis weight load in _run_task receives the hoisted l2_policy.
        load_calls = _calls_by_name(run_task_fn, "_load_trellis_k32_raw_u32")
        assert len(load_calls) == 8
        for call in load_calls:
            has_pos_policy = len(call.args) >= 5
            has_kw_policy = any(k.arg == "l2_policy" for k in call.keywords)
            assert has_pos_policy or has_kw_policy, (
                f"{cls.__name__}._run_task missing l2_policy on weight load"
            )
            if has_pos_policy:
                assert isinstance(call.args[4], ast.Name)
                assert call.args[4].id == "l2_policy"


def test_exl3_mxfp8_compile_specs_bumped_for_evict_first_ptx(monkeypatch) -> None:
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
        capacity_tokens=513,
        hidden_size=512,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="mxfp8",
        device=torch.device("cuda", 0),
    )
    assert launches.c_mx_fc1 is not None
    assert launches.c_mx_fc2 is not None
    mx_fc1_spec = launches.c_mx_fc1[1]
    mx_fc2_spec = launches.c_mx_fc2[1]
    assert mx_fc1_spec.kernel_id == "exl3.mx_fc1_16w_v5"
    assert mx_fc1_spec.version == 8
    assert mx_fc2_spec.kernel_id == "exl3.mx_fc2_16w_v5"
    assert mx_fc2_spec.version == 6


def test_exl3_mxfp8_smem_and_stages_contract() -> None:
    fc1_s2 = exl3_mx.Exl3MxFC1Kernel16W(top_k=8, trellis_bits=2, stages=2)
    fc1_s3 = exl3_mx.Exl3MxFC1Kernel16W(top_k=8, trellis_bits=2, stages=3)
    assert fc1_s2.total_smem_bytes == fc1_s3.total_smem_bytes <= 101376
    assert fc1_s3.trellis_lut_offset % 256 == 0

    fc2_s2 = exl3_mx.Exl3MxFC2Kernel16W(
        top_k=8, trellis_bits=2, stages=2, direct_f32_atomic=False
    )
    fc2_s3 = exl3_mx.Exl3MxFC2Kernel16W(
        top_k=8, trellis_bits=2, stages=3, direct_f32_atomic=False
    )
    assert fc2_s2.total_smem_bytes == fc2_s3.total_smem_bytes <= 101376
    assert fc2_s3.trellis_lut_offset % 256 == 0

    fc2_atomic_s2 = exl3_mx.Exl3MxFC2Kernel16W(
        top_k=8, trellis_bits=2, stages=2, direct_f32_atomic=True
    )
    fc2_atomic_s3 = exl3_mx.Exl3MxFC2Kernel16W(
        top_k=8, trellis_bits=2, stages=3, direct_f32_atomic=True
    )
    assert fc2_atomic_s3.total_smem_bytes <= 101376
    assert (
        fc2_atomic_s3.total_smem_bytes - fc2_atomic_s2.total_smem_bytes
        == fc2_atomic_s3.stage_bytes
    )

    with pytest.raises(ValueError, match="stages must be 2 or 3"):
        exl3_mx.Exl3MxFC1Kernel16W(top_k=8, trellis_bits=2, stages=4)
    with pytest.raises(ValueError, match="stages must be 2 or 3"):
        exl3_mx.Exl3MxFC2Kernel16W(top_k=8, trellis_bits=2, stages=1)
    with pytest.raises(ValueError, match="bits=2"):
        exl3_mx.Exl3MxFC1Kernel16W(top_k=8, trellis_bits=3)
    with pytest.raises(ValueError, match="bits=2"):
        exl3_mx.Exl3MxFC2Kernel16W(top_k=8, trellis_bits=3)


_PTXAS_MIN_VERSION = (12, 9)


def _ptxas_version(path: str) -> tuple[int, int]:
    text = subprocess.run(
        [path, "--version"], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r"release (\d+)\.(\d+)", text)
    return (int(match[1]), int(match[2])) if match else (0, 0)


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


@pytest.mark.parametrize("target", ["sm_120", "sm_121"])
def test_streaming_u32_ptx_assembles_for_sm12x(tmp_path: Path, target: str) -> None:
    ptxas = _find_ptxas()
    if ptxas is None:
        pytest.skip("ptxas >= 12.9 not available in CPU environment")

    policy_ptx, _, _ = _extract_ptx_template(shared_create_l2_evict_first_policy)
    load_ptx, _, _ = _extract_ptx_template(exl3_mx._ld_global_nc_noalloc_l2_hint_u32)

    policy_insn = policy_ptx.replace("$0", "%rd1")
    load_insn = (
        load_ptx.replace("$0", "%r0").replace("$1", "%rd0").replace("$2", "%rd1")
    )
    ptx_src = (
        ".version 8.8\n"
        f".target {target}\n"
        ".address_size 64\n"
        ".visible .entry k(.param .u64 p, .param .u64 out) {\n"
        "  .reg .u64 %rd<3>;\n"
        "  .reg .u32 %r<2>;\n"
        "  ld.param.u64 %rd0, [p];\n"
        "  ld.param.u64 %rd2, [out];\n"
        f"  {policy_insn}\n"
        f"  {load_insn}\n"
        "  st.global.u32 [%rd2], %r0;\n"
        "  ret;\n"
        "}\n"
    )
    ptx_file = tmp_path / f"streaming_u32_{target}.ptx"
    cubin_file = tmp_path / f"streaming_u32_{target}.cubin"
    ptx_file.write_text(ptx_src)
    proc = subprocess.run(
        [ptxas, "--gpu-name", target, str(ptx_file), "-o", str(cubin_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ptxas failed for {target}: {proc.stderr}"


def _is_sm12x_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


@pytest.mark.skipif(not _is_sm12x_cuda(), reason="requires SM12x CUDA")
def test_exl3_mxfp8_evict_first_gpu_execution_and_parity() -> None:
    import cutlass
    import cutlass.cute as cute

    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.quant.lut_e4m3 import (
        LUT_E4M3_DIRECT_TABLE_ENTRIES,
        lut_e4m3_direct_table,
    )
    from b12x._lib.utils.device import current_cuda_stream, get_num_sm
    from b12x.moe._shared.kernels.w4a16.route_pack import pack_topk_routes_by_expert

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    sms = int(get_num_sm(device))
    stream = current_cuda_stream()

    H, I, E, K, bits, m = 512, 256, 8, 2, 2, 513
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=m,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=K,
        trellis_bits=bits,
        prefill_mode="mxfp8",
        device=device,
    )
    max_slots, max_blks, _, inter_words = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=m,
        top_k=K,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        prefill_mode="mxfp8",
    )

    g = torch.Generator(device=device).manual_seed(17)
    w13_numel = 2 * E * (H // 16) * (I // 16) * (8 * bits)
    w2_numel = E * (I // 16) * (H // 16) * (8 * bits)
    w13_u32 = torch.randint(
        0, 2**31 - 1, (w13_numel,), generator=g, dtype=torch.int32, device=device
    ).view(torch.uint32)
    w2_u32 = torch.randint(
        0, 2**31 - 1, (w2_numel,), generator=g, dtype=torch.int32, device=device
    ).view(torch.uint32)
    rot_f16 = (
        torch.randint(0, 2, (E * 3 * I,), generator=g, device=device, dtype=torch.int16)
        * 2
        - 1
    ).to(torch.float16) * 0.5
    sign_patterns = torch.randint(
        0, 8, (E,), generator=g, device=device, dtype=torch.uint8
    )
    sign_table = (
        torch.randint(0, 2, (8 * 3 * I,), generator=g, device=device, dtype=torch.int16)
        * 2
        - 1
    ).to(torch.float16)
    gate_suh = (
        torch.randint(0, 2, (H,), generator=g, device=device, dtype=torch.int16) * 2 - 1
    ).to(torch.float16)
    down_svh = (
        torch.randint(0, 2, (H,), generator=g, device=device, dtype=torch.int16) * 2 - 1
    ).to(torch.float16)

    buffers = erl.Exl3RooflineBuffers(
        x_rot_f16=torch.empty((m, H), dtype=torch.float16, device=device),
        a_scales=torch.empty((m, H // 32), dtype=torch.uint8, device=device),
        intermediate_u32=torch.empty((inter_words,), dtype=torch.uint32, device=device),
        fc1_accum_f32=torch.empty(
            (32 * K * 2 * I,), dtype=torch.float32, device=device
        ),
        y_rot_bf16=torch.empty((m, H), dtype=torch.bfloat16, device=device),
        packed_route_indices=torch.empty(
            (max_slots,), dtype=torch.int32, device=device
        ),
        block_expert_ids=torch.empty((max_blks,), dtype=torch.int32, device=device),
        packed_route_count=torch.empty((1,), dtype=torch.int32, device=device),
        expert_offsets=torch.empty((E + 1,), dtype=torch.int32, device=device),
        expert_counts=torch.empty((E,), dtype=torch.int32, device=device),
        direct_lut=lut_e4m3_direct_table(device),
        w13_u32=w13_u32,
        w2_u32=w2_u32,
        rot_f16=rot_f16,
        rot_u16=rot_f16.view(torch.uint16),
        packed_rot=0,
        sign_patterns=sign_patterns,
        sign_table=sign_table,
        gate_suh=gate_suh,
        down_svh=down_svh,
    )
    a = torch.randn((m, H), generator=g, dtype=torch.bfloat16, device=device) * 0.25
    logits = torch.randn((m, E), generator=g, dtype=torch.float32, device=device)
    top_vals, topk_ids = torch.topk(logits, K, dim=-1)
    topk_weights = torch.softmax(top_vals, dim=-1).to(torch.float32).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()

    # End-to-end roofline MXFP8 prefill into NaN-prefilled output.
    out_e2e = torch.full((m, H), float("nan"), dtype=torch.bfloat16, device=device)
    erl.run_exl3_roofline_moe(
        a=a,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_e2e,
        launches=launches,
        buffers=buffers,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_e2e).all()
    assert float(out_e2e.float().abs().max().item()) > 0.0

    # Verify FC1 stages=2 matches stages=3 bit-for-bit on the same packed inputs.
    rpl = launches.select_route_pack(m, 64)
    pri = buffers.packed_route_indices[: rpl.max_packed_routes]
    bei = buffers.block_expert_ids[: rpl.max_route_blocks]
    pa_u32 = buffers.x_rot_f16.view(torch.uint32).reshape(-1)[: m * (H // 4)]
    asc = buffers.a_scales[:m]
    asc_u32 = asc.view(torch.uint32).reshape(-1)
    launches.c_in_mxfp8(a, buffers.gate_suh, pa_u32, asc, m, stream)
    pack_topk_routes_by_expert(
        topk_ids,
        64,
        E,
        expert_map=None,
        packed_route_indices=pri,
        block_expert_ids=bei,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        launches=rpl,
    )

    sym_a, sym_s, sym_int, sym_r, sym_b, sym_rot = (cute.sym_int() for _ in range(6))
    fc1_s2 = b12x_compile(
        exl3_mx.Exl3MxFC1Kernel16W(top_k=K, trellis_bits=bits, stages=2),
        erl._fake(cutlass.Uint32, (sym_a,)),
        erl._fake(cutlass.Uint32, (sym_s,)),
        erl._fake(cutlass.Uint32, (w13_numel,)),
        erl._fake(cutlass.Uint32, (sym_int,)),
        erl._fake(cutlass.Int32, (sym_r,)),
        erl._fake(cutlass.Int32, (sym_b,)),
        erl._fake(cutlass.Int32, (1,)),
        erl._fake(cutlass.Uint8, (LUT_E4M3_DIRECT_TABLE_ENTRIES,)),
        erl._fake(cutlass.Float16, (sym_rot,)),
        erl._fake(cutlass.Uint16, (sym_rot,)),
        erl._fake(cutlass.Uint8, (E,)),
        erl._fake(cutlass.Float16, (8 * 3 * I,)),
        1,
        1,
        H // 128,
        I // 128,
        0,
        sms,
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "exl3.mx_fc1_16w_v5_test_s2",
            8,
            ("H", H),
            ("I", I),
            ("E", E),
            ("topk", K),
            ("bits", bits),
        ),
    )

    inter_s3 = torch.full_like(buffers.intermediate_u32, 0x7FC00000)
    inter_s2 = torch.full_like(buffers.intermediate_u32, 0x7FC00000)
    launches.c_mx_fc1(
        pa_u32,
        asc_u32,
        buffers.w13_u32,
        inter_s3,
        pri,
        bei,
        buffers.packed_route_count,
        buffers.direct_lut,
        buffers.rot_f16,
        buffers.rot_u16,
        buffers.sign_patterns,
        buffers.sign_table,
        m * K,
        rpl.max_packed_routes,
        H // 128,
        I // 128,
        buffers.packed_rot,
        sms,
        stream,
    )
    fc1_s2(
        pa_u32,
        asc_u32,
        buffers.w13_u32,
        inter_s2,
        pri,
        bei,
        buffers.packed_route_count,
        buffers.direct_lut,
        buffers.rot_f16,
        buffers.rot_u16,
        buffers.sign_patterns,
        buffers.sign_table,
        m * K,
        rpl.max_packed_routes,
        H // 128,
        I // 128,
        buffers.packed_rot,
        sms,
        stream,
    )
    torch.cuda.synchronize()
    assert bool((inter_s3.view(torch.int32) != 0x7FC00000).any().item())
    assert torch.equal(inter_s3, inter_s2)
