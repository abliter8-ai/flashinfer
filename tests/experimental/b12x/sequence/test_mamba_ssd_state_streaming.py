"""Contract, SASS, and GPU parity tests for coherent ld.global.cs / st.global.cs
recurrent-state streaming in sequence.mamba_ssd (_Scan and _Chunked).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_MAMBA_DIR = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "mamba_ssd"
)
_KERNEL_PATH = _MAMBA_DIR / "_kernel.py"
_CHUNKED_PATH = _MAMBA_DIR / "_chunked.py"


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


def test_mamba_ssd_state_streaming_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    ksrc = _KERNEL_PATH.read_text(encoding="utf-8")
    ktree = ast.parse(ksrc, filename=str(_KERNEL_PATH))

    expected_ptx = {
        "_ld_global_cs_v4_u32": (
            "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
        ),
        "_st_global_cs_v4_u32": (
            "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
        ),
        "_ld_global_cs_v2_u32": (
            "ld.global.cs.v2.u32 {$0, $1}, [$2];",
            "=r,=r,l",
        ),
        "_st_global_cs_v2_u32": (
            "st.global.cs.v2.u32 [$0], {$1, $2};",
            "l,r,r",
        ),
        "_st_global_cs_v2_f32": (
            "st.global.cs.v2.f32 [$0], {$1, $2};",
            "l,f,f",
        ),
        "_ld_global_cs_v4_f32": (
            "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
        ),
        "_st_global_cs_v4_f32": (
            "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f",
        ),
    }
    for fn_name, (ptx, constraints) in expected_ptx.items():
        seg = ast.get_source_segment(ksrc, _find_func(ktree, fn_name)) or ""
        assert ptx in seg, f"{fn_name} missing PTX {ptx!r}"
        assert f'"{constraints}"' in seg, (
            f"{fn_name} missing constraints {constraints!r}"
        )
        assert "has_side_effects=True" in seg

    scan_calls = _called_names(_find_func(ktree, "kernel", class_name="_Scan"))
    for needed in (
        "_ld_global_cs_v4_u32",
        "_st_global_cs_v4_u32",
        "_ld_global_cs_v2_u32",
        "_st_global_cs_v2_f32",
    ):
        assert needed in scan_calls
    assert "ld_global_v2_u32" not in scan_calls
    assert "st_global_v2_f32" not in scan_calls
    assert "st_global_v4_u32" not in scan_calls

    csrc = _CHUNKED_PATH.read_text(encoding="utf-8")
    ctree = ast.parse(csrc, filename=str(_CHUNKED_PATH))
    carry_calls = _called_names(_find_func(ctree, "carry", class_name="_Chunked"))
    for needed in (
        "_ld_global_cs_v2_u32",
        "_st_global_cs_v2_u32",
        "_ld_global_cs_v4_f32",
        "_st_global_cs_v4_f32",
    ):
        assert needed in carry_calls
    # Intermediate work scratch stays default-cached for cross-stage L2 reuse.
    assert "ld_global_v4_f32" in carry_calls
    assert "st_global_v4_f32" in carry_calls

    assert 'KernelCompileSpec.from_key("sequence.mamba_ssd", 3, key)' in ksrc
    assert '"sequence.mamba_ssd.chunked", 4, key' in csrc


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_mamba_ssd_state_streaming_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify STACK:0, LDG.E.EF + STG.E.EF SASS, and eager/CUDA-graph bit-exact
    parity on both _Scan and _Chunked across bfloat16 and float32 states.
    """
    torch = _require_sm12x_gpu()
    from dataclasses import asdict

    import b12x._lib.compiler as b12x_comp
    from b12x.sequence.mamba_ssd import _chunked as chunked_mod
    from b12x.sequence.mamba_ssd import _kernel as kernel_mod
    from b12x.sequence.mamba_ssd._tuning import MambaQuery, TUNING
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    ordinal = torch.cuda.current_device()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    kernel_mod.compile_scan.cache_clear()
    chunked_mod.compile_chunked.cache_clear()

    try:
        H, G, D, N = 16, 4, 64, 128

        def _make(B: int, L: int, state_dtype: torch.dtype):
            torch.manual_seed(42 + B + L)
            T_tok = B * L
            x = torch.randn((T_tok, H, D), dtype=torch.bfloat16, device=device) * 0.2
            Bv = torch.randn((T_tok, G, N), dtype=torch.bfloat16, device=device) * 0.2
            Cv = torch.randn((T_tok, G, N), dtype=torch.bfloat16, device=device) * 0.2
            dt = torch.randn((T_tok, H), dtype=torch.float32, device=device) * 0.2
            A = -torch.rand((H,), dtype=torch.float32, device=device) - 1.0
            Dv = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
            bias = torch.randn((H,), dtype=torch.float32, device=device) - 4.0
            state_init = (
                torch.randn((2 * B + 1, H, D, N), dtype=state_dtype, device=device)
                * 0.1
            )
            cu = torch.arange(0, T_tok + 1, L, dtype=torch.int32, device=device)
            src = torch.arange(1, B + 1, dtype=torch.int64, device=device)
            dst = src + B
            fresh = torch.zeros((B,), dtype=torch.bool, device=device)
            ns = torch.tensor([B], dtype=torch.int32, device=device)
            nt = torch.tensor([T_tok], dtype=torch.int32, device=device)
            q = MambaQuery(
                heads=H,
                groups=G,
                head_dim=D,
                dstate=N,
                max_tokens=T_tok,
                max_seqs=B,
                max_slots=2 * B + 1,
                x_stride=H * D,
                b_stride=G * N,
                c_stride=G * N,
                dt_stride=H,
                state_stride=H * D * N,
                state_dtype="bfloat16" if state_dtype == torch.bfloat16 else "float32",
                dt_dtype="float32",
                d_dtype="float32",
                bias_dtype="float32",
                index_dtype="int64",
            )
            geom = tuple(
                sorted((k, v) for k, v in asdict(q).items() if k != "autotune_effort")
            )
            return (
                q,
                geom,
                (x, dt, A, Bv, Cv, Dv, bias, state_init, cu, src, dst, fresh, ns, nt),
            )

        for state_dtype in (torch.bfloat16, torch.float32):
            # 1. _Scan (decode/verify)
            q, geom, args = _make(4, 4, state_dtype)
            x, dt, A, Bv, Cv, Dv, bias, state_init, cu, src, dst, fresh, ns, nt = args
            prog = kernel_mod.compile_scan(geom, ordinal)
            state = state_init.clone()
            out = torch.full_like(x, float("nan"))
            ops = (x, dt, A, Bv, Cv, Dv, bias, state, cu, src, dst, fresh, ns, nt, out)
            kernel_mod.launch(prog, q, ops)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and out.abs().sum().item() > 0
            assert torch.isfinite(state).all()
            eager_out, eager_st = out.clone(), state.clone()

            g = torch.cuda.CUDAGraph()
            state.copy_(state_init)
            out.fill_(float("nan"))
            with torch.cuda.graph(g):
                kernel_mod.launch(prog, q, ops)
            state.copy_(state_init)
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(state, eager_st)

            # 2. _Chunked (prefill)
            qc, geomc, argsc = _make(2, 128, state_dtype)
            (
                xc,
                dtc,
                Ac,
                Bc,
                Cc,
                Dc,
                biasc,
                st_init_c,
                cuc,
                srcc,
                dstc,
                freshc,
                nsc,
                ntc,
            ) = argsc
            cfg = TUNING.default_config(qc, device)
            progc = chunked_mod.compile_chunked(
                geomc, tuple(sorted(asdict(cfg).items())), ordinal
            )
            statec = st_init_c.clone()
            outc = torch.full_like(xc, float("nan"))
            workc = torch.empty(
                (chunked_mod.workspace_elements(qc) * 4,),
                dtype=torch.uint8,
                device=device,
            )
            opsc = (
                xc,
                dtc,
                Ac,
                Bc,
                Cc,
                Dc,
                biasc,
                statec,
                cuc,
                srcc,
                dstc,
                freshc,
                nsc,
                ntc,
                outc,
                workc,
            )
            kernel_mod.launch(progc, qc, opsc)
            torch.cuda.synchronize()
            assert torch.isfinite(outc).all() and outc.abs().sum().item() > 0
            assert torch.isfinite(statec).all()
            eager_outc, eager_stc = outc.clone(), statec.clone()

            gc = torch.cuda.CUDAGraph()
            statec.copy_(st_init_c)
            outc.fill_(float("nan"))
            with torch.cuda.graph(gc):
                kernel_mod.launch(progc, qc, opsc)
            statec.copy_(st_init_c)
            outc.fill_(float("nan"))
            gc.replay()
            torch.cuda.synchronize()
            assert torch.equal(outc, eager_outc)
            assert torch.equal(statec, eager_stc)

        # Verify STACK:0 and LDG.E.EF + STG.E.EF in compiled cubins.
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) >= 4
        ef_cubins = 0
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
                if "LDG.E.EF" in sass and "STG.E.EF" in sass:
                    ef_cubins += 1
        assert ef_cubins >= 4, f"Expected >= 4 EF cubins, found {ef_cubins}"
    finally:
        kernel_mod.compile_scan.cache_clear()
        chunked_mod.compile_chunked.cache_clear()
        b12x_comp.clear_compile_cache()
