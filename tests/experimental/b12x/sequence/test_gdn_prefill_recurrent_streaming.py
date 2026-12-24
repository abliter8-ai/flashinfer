"""Contract, SASS, and GPU parity tests for coherent ld.global.cs / st.global.cs
recurrent-state streaming in sequence/gdn_prefill/_recurrent.py.
"""

from __future__ import annotations

import ast
import math
import pathlib
import subprocess

import pytest

_REC_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_prefill"
    / "_recurrent.py"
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
            raise AssertionError(f"Class {class_name!r} not found")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or tree}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_gdn_prefill_recurrent_streaming_source_contract() -> None:
    """Pure-CPU AST check (collectible without torch/cutlass/triton/cuda)."""
    src = _REC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_REC_PATH))

    ld_seg = ast.get_source_segment(src, _find_func(tree, "_ld_global_cs_f32")) or ""
    assert '"ld.global.cs.f32 $0, [$1];"' in ld_seg
    assert '"=f,l"' in ld_seg
    assert "has_side_effects=True" in ld_seg

    st_seg = ast.get_source_segment(src, _find_func(tree, "_st_global_cs_f32")) or ""
    assert '"st.global.cs.f32 [$0], $1;"' in st_seg
    assert '"l,f"' in st_seg
    assert "None," in st_seg
    assert "has_side_effects=True" in st_seg

    store_calls = _called_names(
        _find_func(tree, "_store", class_name="_RecurrentPrefill")
    )
    assert "_st_global_cs_f32" in store_calls

    kernel_calls = _called_names(
        _find_func(tree, "kernel", class_name="_RecurrentPrefill")
    )
    assert "_ld_global_cs_f32" in kernel_calls
    assert "_store" in kernel_calls

    assert '"sequence.gdn_prefill.recurrent_fp32", 2, key[:-1]' in src


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_gdn_prefill_recurrent_streaming_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify eager + CUDA-graph bit-exact parity, STACK:0, and LDG.E.EF / STG.E.EF
    emission for both checkpoint_export=False and checkpoint_export=True.
    """
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.sequence.gdn_prefill import _recurrent as rec_mod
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
    rec_mod._PROGRAMS.clear()

    try:
        B, L, H = 4, 8, 8
        T_tok = B * L
        slots = 3 * B + 2
        torch.manual_seed(53)
        q = (
            torch.randn((T_tok, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        k = (
            torch.randn((T_tok, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        v = (
            torch.randn((T_tok, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        raw_g = (
            torch.randn((T_tok, H), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        raw_beta = (
            torch.randn((T_tok, H), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        a_log = torch.randn((H,), dtype=torch.float32, device=device) * 0.1
        dt_bias = torch.randn((H,), dtype=torch.float32, device=device) * 0.1
        cu = torch.arange(0, T_tok + 1, L, dtype=torch.int32, device=device)
        init_idx = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        fin_idx = (init_idx + B).unsqueeze(1).contiguous()
        cp_idx = init_idx + 2 * B
        num_seqs = torch.tensor([B], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([T_tok], dtype=torch.int32, device=device)
        state_init = (
            torch.randn((slots, H, 128, 128), dtype=torch.float32, device=device) * 0.1
        )
        scale = 1.0 / math.sqrt(128.0)

        for ckpt in (False, True):
            offsets = torch.full(
                (B,), L // 2 if ckpt else 0, dtype=torch.int32, device=device
            )
            state = state_init.clone()
            out = torch.full(
                (T_tok, H, 128), float("nan"), dtype=torch.bfloat16, device=device
            )
            caps = SimpleNamespace(
                max_seqs=B,
                key_heads=H,
                value_heads=H,
                qk_l2norm=True,
                checkpoint_export=ckpt,
                null_state_index=0,
            )
            binding = SimpleNamespace(
                _state=SimpleNamespace(caps=caps),
                q=q,
                k=k,
                v=v,
                raw_g=raw_g,
                raw_beta=raw_beta,
                A_log=a_log,
                dt_bias=dt_bias,
                recurrent_state=state,
                output=out,
                cu_seqlens=cu,
                initial_state_indices=init_idx,
                final_state_indices=fin_idx,
                checkpoint_state_indices=cp_idx,
                checkpoint_offsets=offsets,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
                token_capacity=T_tok,
                seq_capacity=B,
            )
            (launch,) = rec_mod.compile_binding(binding)
            launch(binding, scale, 1e-6)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and out.abs().sum().item() > 0
            assert torch.isfinite(state).all()
            assert not torch.equal(state[fin_idx[:, 0]], state_init[fin_idx[:, 0]])
            if ckpt:
                assert not torch.equal(state[cp_idx], state_init[cp_idx])
            eager_out = out.clone()
            eager_state = state.clone()

            graph = torch.cuda.CUDAGraph()
            state.copy_(state_init)
            out.fill_(float("nan"))
            with torch.cuda.graph(graph):
                launch(binding, scale, 1e-6)
            state.copy_(state_init)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(state, eager_state)

        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) == 2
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
                assert "LDG.E.EF" in sass, f"Missing LDG.E.EF in {obj.name}"
                assert "STG.E.EF" in sass, f"Missing STG.E.EF in {obj.name}"
    finally:
        rec_mod._PROGRAMS.clear()
        b12x_comp.clear_compile_cache()
