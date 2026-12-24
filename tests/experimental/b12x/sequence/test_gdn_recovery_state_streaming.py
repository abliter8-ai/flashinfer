"""Contract, SASS, and GPU parity tests for coherent ld.global.cs / st.global.cs
recurrent-state streaming in gdn_decode._recovery (_Verify and _Commit).
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess

import pytest

_RECOVERY_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_decode"
    / "_recovery.py"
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


def test_gdn_recovery_state_streaming_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _RECOVERY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_RECOVERY_PATH))

    ld_seg = ast.get_source_segment(src, _find_func(tree, "_ld_global_cs_f32")) or ""
    assert '"ld.global.cs.f32 $0, [$1];"' in ld_seg
    assert '"=f,l"' in ld_seg
    assert "has_side_effects=True" in ld_seg

    st_seg = ast.get_source_segment(src, _find_func(tree, "_st_global_cs_f32")) or ""
    assert '"st.global.cs.f32 [$0], $1;"' in st_seg
    assert '"l,f"' in st_seg
    assert "has_side_effects=True" in st_seg

    verify_calls = _called_names(_find_func(tree, "kernel", class_name="_Verify"))
    assert "_ld_global_cs_f32" in verify_calls

    commit_calls = _called_names(_find_func(tree, "kernel", class_name="_Commit"))
    assert "_ld_global_cs_f32" in commit_calls
    assert "_st_global_cs_f32" in commit_calls

    assert '"sequence.gdn_decode.kda_verify_records", 3, key' in src
    assert '"sequence.gdn_decode.kda_commit_records", 2, key' in src


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_gdn_recovery_state_streaming_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify STACK:0, LDG.E.EF / STG.E.EF SASS, and eager/CUDA-graph bit-exact
    parity on both _Verify and _Commit (including boundary checkpoint writes).
    """
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.sequence import gdn_decode as gdn
    from b12x.sequence.gdn_decode import _recovery as recovery_mod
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
        B, H, W = 4, 8, 4
        slots = 3 * B + 2
        T_tok = B * W
        torch.manual_seed(77)
        mixed_qkv = (
            torch.randn((T_tok, 3 * H * 128), dtype=torch.bfloat16, device=device) * 0.2
        )
        raw_g = torch.randn((T_tok, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        raw_beta = torch.randn((T_tok, H), dtype=torch.bfloat16, device=device) * 0.2
        z = torch.randn((T_tok, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        a_log = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
        dt_bias = torch.randn((H, 128), dtype=torch.float32, device=device) * 0.1
        norm_w = (
            1.0 + torch.randn((128,), dtype=torch.float32, device=device) * 0.05
        ).contiguous()
        state_init = (
            torch.randn((slots, H, 128, 128), dtype=torch.float32, device=device) * 0.1
        )
        qsl = torch.arange(0, T_tok + 1, W, dtype=torch.int32, device=device)
        src_col = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        bnd_col = src_col + B
        dst_col = src_col + 2 * B
        state_idx = src_col.unsqueeze(1).repeat(1, W).contiguous()
        state_idx[:, W - 1] = dst_col
        accepted = torch.full((B,), W - 1, dtype=torch.int32, device=device)
        num_seqs = torch.tensor([B], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([T_tok], dtype=torch.int32, device=device)
        out = torch.zeros((T_tok, H, 128), dtype=torch.bfloat16, device=device)
        corr = torch.zeros((slots, H, W, 128), dtype=torch.float32, device=device)
        kg = torch.zeros((slots, H, W, 256), dtype=torch.bfloat16, device=device)
        state = state_init.clone()

        caps = gdn.Caps(
            device=device,
            max_tokens=T_tok,
            max_seqs=B,
            max_state_slots=slots,
            key_heads=H,
            value_heads=H,
            state_dtype=torch.float32,
            gate_activation="sigmoid",
            state_index_columns=W,
            null_state_index=0,
            recover_speculative_state=True,
        )
        inv = gdn.invocation_from_tensors(
            caps,
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_w,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_idx,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out,
            correction_cache=corr,
            kg_cache=kg,
        )
        query = gdn.plan(caps, invocation=inv).query
        s_str = torch.tensor([state.stride(0)], dtype=torch.int64, device=device)
        c_str = torch.tensor([corr.stride(0)], dtype=torch.int64, device=device)
        k_str = torch.tensor([kg.stride(0)], dtype=torch.int64, device=device)
        bnd_len = torch.full((B,), 1, dtype=torch.int32, device=device)
        lengths = torch.full((B,), W - 1, dtype=torch.int32, device=device)
        v_bind = SimpleNamespace(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_idx,
            num_seqs=num_seqs,
            output=out,
            correction_cache=corr,
            kg_cache=kg,
        )
        c_bind = SimpleNamespace(
            tensors=(
                torch.tensor([state.data_ptr()], dtype=torch.int64, device=device),
                s_str,
                torch.tensor([corr.data_ptr()], dtype=torch.int64, device=device),
                c_str,
                torch.tensor([kg.data_ptr()], dtype=torch.int64, device=device),
                k_str,
                a_log.contiguous(),
                dt_bias.contiguous(),
                state_idx,
                lengths,
                dst_col,
                bnd_col,
                bnd_len,
            ),
            batch=B,
            layers=1,
        )

        ref_out = ref_corr = ref_kg = ref_state = None
        for block_v in (16, 32):
            verify_fn, commit_fn = recovery_mod.compile_recovery(
                query, SimpleNamespace(recurrent_block_v=block_v)
            )

            # 1. _Verify eager + CUDA-graph replay parity
            state.copy_(state_init)
            out.zero_()
            corr.zero_()
            kg.zero_()
            verify_fn(v_bind, scale=128**-0.5, lower_bound=-5.0)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and out.abs().sum().item() > 0
            assert torch.equal(state, state_init)
            eager_out, eager_corr, eager_kg = out.clone(), corr.clone(), kg.clone()
            if ref_out is None:
                ref_out, ref_corr, ref_kg = eager_out, eager_corr, eager_kg
            else:
                assert torch.equal(eager_out, ref_out)
                assert torch.equal(eager_corr, ref_corr)
                assert torch.equal(eager_kg, ref_kg)

            g_v = torch.cuda.CUDAGraph()
            out.zero_()
            corr.zero_()
            kg.zero_()
            with torch.cuda.graph(g_v):
                verify_fn(v_bind, scale=128**-0.5, lower_bound=-5.0)
            out.zero_()
            corr.zero_()
            kg.zero_()
            g_v.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(corr, eager_corr)
            assert torch.equal(kg, eager_kg)

            # 2. _Commit eager + CUDA-graph replay parity (including boundary writes)
            state.copy_(state_init)
            commit_fn(c_bind, lower_bound=-5.0)
            torch.cuda.synchronize()
            assert torch.isfinite(state).all()
            assert not torch.equal(state[dst_col], state_init[dst_col])
            assert not torch.equal(state[bnd_col], state_init[bnd_col])
            eager_state = state.clone()
            if ref_state is None:
                ref_state = eager_state
            else:
                assert torch.equal(eager_state, ref_state)

            g_c = torch.cuda.CUDAGraph()
            state.copy_(state_init)
            with torch.cuda.graph(g_c):
                commit_fn(c_bind, lower_bound=-5.0)
            state.copy_(state_init)
            g_c.replay()
            torch.cuda.synchronize()
            assert torch.equal(state, eager_state)

        # 3. Verify STACK:0, _Commit REG<=48, and LDG.E.EF / STG.E.EF on both block_v=16 & 32.
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) == 4
        verify_ok = 0
        commit_ok = 0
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
                has_ldg = "LDG.E.EF" in sass
                has_stg = "STG.E.EF" in sass
                if has_ldg and has_stg:
                    reg_match = re.search(r"REG:(\d+)", res)
                    assert reg_match is not None and int(reg_match.group(1)) <= 48, (
                        f"Commit register regression in {obj.name}:\n{res}"
                    )
                    commit_ok += 1
                elif has_ldg:
                    verify_ok += 1
        assert verify_ok == 2 and commit_ok == 2
    finally:
        b12x_comp.clear_compile_cache()
