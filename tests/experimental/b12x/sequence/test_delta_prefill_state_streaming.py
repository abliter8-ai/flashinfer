"""Tests for selective cache-streaming FP32 state loads/stores in delta_prefill."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CUTE_KERNELS_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "_shared"
    / "delta_prefill"
    / "_cute_kernels.py"
)
_PARALLEL_KERNELS_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_prefill"
    / "_parallel_kernels.py"
)


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _find_method(tree: ast.AST, cls_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {cls_name}.{method_name} not found")


def test_delta_prefill_streaming_state_ast_and_compile_spec():
    src = _CUTE_KERNELS_PATH.read_text()
    tree = ast.parse(src)

    expected_asm = {
        "_ld_global_cs_v2_f32": "ld.global.cs.v2.f32",
        "_st_global_cs_v2_f32": "st.global.cs.v2.f32",
        "_ld_global_cs_f32": "ld.global.cs.f32",
        "_st_global_cs_f32": "st.global.cs.f32",
        "_ld_global_v2_f32": "ld.global.v2.f32",
    }
    for fn_name, opcode in expected_asm.items():
        fn = _find_function(tree, fn_name)
        asm_calls = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "inline_asm"
        ]
        assert len(asm_calls) == 1, fn_name
        call = asm_calls[0]
        assert isinstance(call.args[2], ast.Constant) and opcode in str(
            call.args[2].value
        )
        side_effects = {
            kw.arg: kw.value for kw in call.keywords if kw.arg == "has_side_effects"
        }
        assert isinstance(side_effects["has_side_effects"], ast.Constant)
        assert side_effects["has_side_effects"].value is True
        if fn_name.startswith("_st_"):
            assert (
                isinstance(call.args[0], ast.Constant) and call.args[0].value is None
            ), f"{fn_name} must use None return type for void inline_asm"

    for method_name, calls in (
        (
            "_load_state",
            {"_ld_global_cs_v2_f32", "_ld_global_cs_f32", "_ld_global_v2_f32"},
        ),
        (
            "_store_state",
            {"_st_global_cs_v2_f32", "_st_global_cs_f32", "st_global_v2_f32"},
        ),
    ):
        method = _find_method(tree, "_RecurrenceKernel", method_name)
        kw_names = [a.arg for a in method.args.kwonlyargs]
        assert "streaming" in kw_names, method_name
        s_idx = kw_names.index("streaming")
        default_node = method.args.kw_defaults[s_idx]
        assert isinstance(default_node, ast.Constant) and default_node.value is False, (
            f"{method_name}.streaming must default to False so subclasses opt in explicitly"
        )
        called = {
            n.func.id
            for n in ast.walk(method)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        assert calls <= called, (method_name, called)

    # Verify compile-spec versions via AST (independent of formatting).
    rec_specs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_key"
        and len(n.args) >= 2
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "sequence.delta_prefill.recurrence"
    ]
    assert len(rec_specs) == 1
    assert (
        isinstance(rec_specs[0].args[1], ast.Constant)
        and rec_specs[0].args[1].value == 5
    )

    parallel_tree = ast.parse(_PARALLEL_KERNELS_PATH.read_text())
    bound_specs = [
        n
        for n in ast.walk(parallel_tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_key"
        and len(n.args) >= 2
        and isinstance(n.args[1], ast.IfExp)
        and isinstance(n.args[1].body, ast.Constant)
        and n.args[1].body.value == 4
    ]
    assert len(bound_specs) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_delta_prefill_streaming_state_gpu_parity_cudagraph_and_sass(
    monkeypatch, tmp_path
):
    from b12x._lib import compiler as b12x_compiler
    from b12x.preparation.device import detect_device
    from b12x.sequence import gdn_prefill, kda_prefill
    from b12x.sequence._shared.delta_prefill import _cute_kernels as dk
    from b12x.sequence.gdn_prefill import _parallel_kernels as pk
    from b12x.sequence.gdn_prefill._tuning import TUNING as GDN_TUNING
    from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()

    # 1. GDN sequential parity (aligned + 4-byte unaligned fallback + live checkpoint export + CUDAGraph).
    gdn_case = PrefillCase("gdn", 16, 32, (64, 32, 64, 48))
    gdn_inp = make_inputs(gdn_case, device="cuda:0")
    B = len(gdn_case.lengths)
    tot = sum(gdn_case.lengths)
    # Allocate an extra checkpoint slot and enable a live multiple-of-16 checkpoint offset.
    base_slots = int(gdn_inp["recurrent_state"].shape[0])
    extra_state = torch.zeros(
        (1, *gdn_inp["recurrent_state"].shape[1:]),
        dtype=gdn_inp["recurrent_state"].dtype,
        device="cuda:0",
    )
    gdn_inp["recurrent_state"] = torch.cat(
        [gdn_inp["recurrent_state"], extra_state], dim=0
    )
    gdn_inp["checkpoint_state_indices"] = gdn_inp["checkpoint_state_indices"].clone()
    gdn_inp["checkpoint_offsets"] = gdn_inp["checkpoint_offsets"].clone()
    gdn_inp["checkpoint_state_indices"][0] = base_slots
    gdn_inp["checkpoint_offsets"][0] = 32

    gdn_caps = gdn_prefill.Caps(
        device="cuda:0",
        max_tokens=tot,
        max_seqs=B,
        max_state_slots=base_slots + 1,
        key_heads=16,
        value_heads=32,
        checkpoint_export=True,
        null_state_index=0,
    )
    gdn_plan = gdn_prefill.plan(gdn_caps)
    scratch = torch.empty(
        (gdn_plan.scratch_specs()[0].nbytes,), dtype=torch.uint8, device="cuda:0"
    )

    def _bind_gdn(state_tensor, out_tensor):
        kw = dict(gdn_inp)
        kw["a"] = kw.pop("raw_g")
        kw["b"] = kw.pop("raw_beta")
        kw["recurrent_state"] = state_tensor
        kw["output"] = out_tensor
        kw["scratch"] = scratch
        return gdn_prefill.bind(gdn_plan, **kw)

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    b12x_compiler.clear_compile_cache()
    dk.clear_caches()
    pk._CACHE.clear()
    try:
        state_aligned = gdn_inp["recurrent_state"].clone()
        out_aligned = torch.full_like(gdn_inp["output"], float("nan"))
        bind_aligned = _bind_gdn(state_aligned, out_aligned)
        gdn_prefill.run(bind_aligned)
        torch.cuda.synchronize()
        assert state_aligned[base_slots].abs().max().item() > 0.0

        # Verify 4-byte-aligned (non-8-byte-aligned) base address fallback path.
        flat_pad = torch.empty(
            (gdn_inp["recurrent_state"].numel() + 1,),
            dtype=torch.float32,
            device="cuda:0",
        )
        state_unaligned = flat_pad[1:].view_as(gdn_inp["recurrent_state"])
        assert state_unaligned.data_ptr() % 8 == 4
        state_unaligned.copy_(gdn_inp["recurrent_state"])
        out_unaligned = torch.full_like(gdn_inp["output"], float("nan"))
        bind_unaligned = _bind_gdn(state_unaligned, out_unaligned)
        gdn_prefill.run(bind_unaligned)
        torch.cuda.synchronize()

        assert torch.equal(out_aligned, out_unaligned)
        assert torch.equal(state_aligned, state_unaligned)

        ref_state = gdn_inp["recurrent_state"].clone()
        ref_out = gdn_prefill.reference.prefill_gdn(
            gdn_inp["q"],
            gdn_inp["k"],
            gdn_inp["v"],
            gdn_inp["raw_g"],
            gdn_inp["raw_beta"],
            gdn_inp["A_log"],
            gdn_inp["dt_bias"],
            ref_state,
            gdn_inp["cu_seqlens"],
            gdn_inp["initial_state_indices"],
            gdn_inp["final_state_indices"],
            gdn_inp["checkpoint_state_indices"],
            gdn_inp["checkpoint_offsets"],
            gdn_inp["num_seqs"],
            gdn_inp["num_tokens"],
            null_state_index=0,
        )
        torch.testing.assert_close(
            out_aligned.float(), ref_out.float(), atol=5e-2, rtol=5e-2
        )
        torch.testing.assert_close(state_aligned, ref_state, atol=5e-2, rtol=5e-2)

        # CUDAGraph capture & replay check.
        state_graph = gdn_inp["recurrent_state"].clone()
        out_graph = torch.full_like(gdn_inp["output"], float("nan"))
        bind_graph = _bind_gdn(state_graph, out_graph)
        gdn_prefill.run(bind_graph)
        torch.cuda.synchronize()
        state_graph.copy_(gdn_inp["recurrent_state"])
        out_graph.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gdn_prefill.run(bind_graph)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_aligned)
        assert torch.equal(state_graph, state_aligned)

        # 1b. Multi-window GDN parity (exercises default-cached final carry-over).
        mw_case = PrefillCase("gdn", 16, 32, (2048,))
        mw_inp = make_inputs(mw_case, device="cuda:0")
        mw_caps = gdn_prefill.Caps(
            device="cuda:0",
            max_tokens=2048,
            max_seqs=1,
            max_state_slots=int(mw_inp["recurrent_state"].shape[0]),
            key_heads=16,
            value_heads=32,
            checkpoint_export=False,
            null_state_index=0,
        )
        mw_plan = gdn_prefill.plan(mw_caps)
        mw_state = mw_inp["recurrent_state"].clone()
        mw_out = torch.full_like(mw_inp["output"], float("nan"))
        mw_kw = dict(mw_inp)
        mw_kw["a"] = mw_kw.pop("raw_g")
        mw_kw["b"] = mw_kw.pop("raw_beta")
        mw_kw["recurrent_state"] = mw_state
        mw_kw["output"] = mw_out
        mw_kw["scratch"] = torch.empty(
            (mw_plan.scratch_specs()[0].nbytes,), dtype=torch.uint8, device="cuda:0"
        )
        mw_bind = gdn_prefill.bind(mw_plan, **mw_kw)
        assert mw_bind._state.max_windows > 1
        gdn_prefill.run(mw_bind)
        torch.cuda.synchronize()
        mw_ref_state = mw_inp["recurrent_state"].clone()
        mw_ref_out = gdn_prefill.reference.prefill_gdn(
            mw_inp["q"],
            mw_inp["k"],
            mw_inp["v"],
            mw_inp["raw_g"],
            mw_inp["raw_beta"],
            mw_inp["A_log"],
            mw_inp["dt_bias"],
            mw_ref_state,
            mw_inp["cu_seqlens"],
            mw_inp["initial_state_indices"],
            mw_inp["final_state_indices"],
            mw_inp["checkpoint_state_indices"],
            mw_inp["checkpoint_offsets"],
            mw_inp["num_seqs"],
            mw_inp["num_tokens"],
            null_state_index=0,
        )
        torch.testing.assert_close(
            mw_out.float(), mw_ref_out.float(), atol=5e-2, rtol=5e-2
        )
        torch.testing.assert_close(mw_state, mw_ref_state, atol=5e-2, rtol=5e-2)

        # 1c. Chunk-parallel GDN parity + BoundaryKernel / summary_mode SASS check.
        cp_case = PrefillCase("gdn", 16, 32, (1024,))
        cp_inp = make_inputs(cp_case, device="cuda:0")
        cp_caps = gdn_prefill.Caps(
            device="cuda:0",
            max_tokens=1024,
            max_seqs=1,
            max_state_slots=int(cp_inp["recurrent_state"].shape[0]),
            key_heads=16,
            value_heads=32,
            checkpoint_export=False,
            null_state_index=0,
        )
        cp_base_plan = gdn_prefill.plan(cp_caps)
        dev_id = detect_device(0).identity
        cp_choices = [
            c
            for _, c in GDN_TUNING.choices(cp_base_plan.query, dev_id)
            if c.algorithm == "chunk_parallel"
        ]
        assert cp_choices, "Expected a legal chunk_parallel configuration"
        cp_cfg = cp_choices[0]
        cp_plan = gdn_prefill.plan(cp_caps, override=cp_cfg)
        cp_state = cp_inp["recurrent_state"].clone()
        cp_out = torch.full_like(cp_inp["output"], float("nan"))
        cp_kw = dict(cp_inp)
        cp_kw["a"] = cp_kw.pop("raw_g")
        cp_kw["b"] = cp_kw.pop("raw_beta")
        cp_kw["recurrent_state"] = cp_state
        cp_kw["output"] = cp_out
        cp_kw["scratch"] = torch.empty(
            (cp_plan.scratch_specs()[0].nbytes,), dtype=torch.uint8, device="cuda:0"
        )
        cp_bind = gdn_prefill.bind(cp_plan, **cp_kw)
        gdn_prefill.run(cp_bind)
        torch.cuda.synchronize()
        cp_ref_state = cp_inp["recurrent_state"].clone()
        cp_ref_out = gdn_prefill.reference.prefill_gdn(
            cp_inp["q"],
            cp_inp["k"],
            cp_inp["v"],
            cp_inp["raw_g"],
            cp_inp["raw_beta"],
            cp_inp["A_log"],
            cp_inp["dt_bias"],
            cp_ref_state,
            cp_inp["cu_seqlens"],
            cp_inp["initial_state_indices"],
            cp_inp["final_state_indices"],
            cp_inp["checkpoint_state_indices"],
            cp_inp["checkpoint_offsets"],
            cp_inp["num_seqs"],
            cp_inp["num_tokens"],
            null_state_index=0,
        )
        torch.testing.assert_close(
            cp_out.float(), cp_ref_out.float(), atol=5e-2, rtol=5e-2
        )
        torch.testing.assert_close(cp_state, cp_ref_state, atol=5e-2, rtol=5e-2)

        # 2. KDA parity check.
        kda_case = PrefillCase("kda", 32, 32, (64, 64))
        kda_inp = make_inputs(kda_case, device="cuda:0")
        kda_caps = kda_prefill.Caps(
            device="cuda:0",
            max_tokens=128,
            max_seqs=2,
            max_state_slots=int(kda_inp["recurrent_state"].shape[0]),
            heads=32,
            checkpoint_export=False,
            null_state_index=0,
        )
        kda_plan = kda_prefill.plan(kda_caps)
        kda_state = kda_inp["recurrent_state"].clone()
        kda_out = torch.full_like(kda_inp["output"], float("nan"))
        kda_bind = kda_prefill.bind(
            kda_plan,
            **dict(
                kda_inp,
                recurrent_state=kda_state,
                output=kda_out,
                scratch=torch.empty(
                    (kda_plan.scratch_specs()[0].nbytes,),
                    dtype=torch.uint8,
                    device="cuda:0",
                ),
            ),
        )
        kda_prefill.run(kda_bind, lower_bound=-5.0)
        torch.cuda.synchronize()
        kda_ref_state = kda_inp["recurrent_state"].clone()
        kda_ref_out = kda_prefill.reference.prefill_kda(
            kda_inp["q"],
            kda_inp["k"],
            kda_inp["v"],
            kda_inp["raw_g"],
            kda_inp["raw_beta"],
            kda_inp["A_log"],
            kda_inp["dt_bias"],
            kda_ref_state,
            kda_inp["cu_seqlens"],
            kda_inp["initial_state_indices"],
            kda_inp["final_state_indices"],
            kda_inp["checkpoint_state_indices"],
            kda_inp["checkpoint_offsets"],
            kda_inp["num_seqs"],
            kda_inp["num_tokens"],
            lower_bound=-5.0,
            null_state_index=0,
        )
        torch.testing.assert_close(
            kda_out.float(), kda_ref_out.float(), atol=5e-2, rtol=5e-2
        )
        torch.testing.assert_close(kda_state, kda_ref_state, atol=5e-2, rtol=5e-2)

        # 3. SASS & resource usage audit across sequential, multi-window, and chunk_parallel cubins.
        if cuobjdump is not None:
            found_recurrence = False
            found_streaming_store = False
            found_cached_carry = False
            found_boundary = False
            found_parallel_cached_store = False
            for obj_path in sorted(tmp_path.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    if "_BoundaryKernel" in sass:
                        found_boundary = True
                        assert "STACK:0" in res
                        assert "LDG.E.64" in sass
                        assert "LDG.E.EF.64" not in sass
                        assert "STG.E.EF.64" not in sass
                        continue
                    if "_RecurrenceKernel" not in sass:
                        continue
                    found_recurrence = True
                    assert "STACK:0" in res
                    m = re.search(r"REG:(\d+)", res)
                    assert m is not None and int(m.group(1)) <= 168, res
                    if "STG.E.EF.64" in sass:
                        found_streaming_store = True
                    if "STG.E.64" in sass and "LDG.E.64" in sass:
                        found_cached_carry = True
                    if "STG.E.64" in sass and "STG.E.EF.64" not in sass:
                        found_parallel_cached_store = True
            assert found_recurrence, "No _RecurrenceKernel cubin found"
            assert found_streaming_store, (
                "Expected sequential single-window STG.E.EF.64"
            )
            assert found_cached_carry, "Expected default-cached LDG.E.64/STG.E.64"
            assert found_boundary, "No _BoundaryKernel cubin found"
            assert found_parallel_cached_store, (
                "Expected chunk_parallel/multi-window cubin with cached STG.E.64 and no STG.E.EF.64"
            )
    finally:
        b12x_compiler.clear_compile_cache()
        dk.clear_caches()
        pk._CACHE.clear()
