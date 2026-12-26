"""Contract, SASS, and GPU parity tests for L2::evict_first recurrent-state reads
in _FusedVerify (KDA) and _ScalarGdnFusedVerify (equal-head scalar-GDN).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_KERNEL_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdn_decode"
    / "_fused_verify.py"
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
    raise AssertionError(f"Function {name!r} not found in {class_name or _KERNEL_PATH}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_gdn_fused_verify_evict_first_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_KERNEL_PATH))

    f32_src = (
        ast.get_source_segment(src, _find_func(tree, "_ld_global_nc_l2_hint_f32")) or ""
    )
    assert "ld.global.nc.L2::cache_hint.f32" in f32_src
    assert "has_side_effects=True" in f32_src

    kda_kernel = _find_func(tree, "kernel", class_name="_FusedVerify")
    kda_calls = _called_names(kda_kernel)
    assert "create_l2_evict_first_policy" in kda_calls
    assert "_ld_global_nc_l2_hint_f32" in kda_calls

    sgdn_kernel = _find_func(tree, "kernel", class_name="_ScalarGdnFusedVerify")
    sgdn_calls = _called_names(sgdn_kernel)
    assert "create_l2_evict_first_policy" in sgdn_calls
    assert "ld_global_nc_l2_hint_v4_u32" in sgdn_calls
    assert "ld_global_nc_v4_u32" not in sgdn_calls

    # Both compile-spec versions bumped to v4 at all compile sites.
    assert src.count('"sequence.gdn_decode.scalar_gdn_fused_verify", 4,') == 2
    assert src.count('"sequence.gdn_decode.kda_fused_verify", 4,') == 2


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_scalar_gdn_and_kda_fused_verify_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify STACK:0, L2 cache-policy SASS, and CUDA-graph parity on both
    _ScalarGdnFusedVerify (equal-head scalar-GDN) and _FusedVerify (KDA).
    """
    torch = _require_sm12x_gpu()
    from types import SimpleNamespace

    import b12x._lib.compiler as b12x_comp
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence import gdn_decode as gdn, short_conv
    from b12x.sequence.gdn_decode import _fused_verify as fv
    from b12x.sequence.gdn_decode._tuning import GdnQuery
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    fv._compile_fused_verify.cache_clear()
    try:
        # 1. Equal-head scalar-GDN (_ScalarGdnFusedVerify)
        B, H, W = 4, 8, 4
        slots, tokens = B + 2, B * W
        channels = 3 * H * 128
        torch.manual_seed(101)
        conv_in = (
            torch.randn((tokens, channels), dtype=torch.bfloat16, device=device) * 0.2
        )
        conv_w = torch.randn((channels, 4), dtype=torch.bfloat16, device=device) * 0.2
        conv_state_init = (
            torch.randn(
                (slots, channels, 3 + W - 1), dtype=torch.bfloat16, device=device
            )
            * 0.2
        )
        conv_state = conv_state_init.clone()
        qsl = torch.arange(0, tokens + 1, W, dtype=torch.int32, device=device)
        slot_ids = torch.arange(1, B + 1, dtype=torch.int64, device=device)
        is_fresh = torch.zeros((B,), dtype=torch.bool, device=device)
        accepted = torch.ones((B,), dtype=torch.int32, device=device)
        num_seqs = torch.tensor([B], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
        conv_out = torch.empty_like(conv_in)

        conv_caps = short_conv.Caps(
            device=device,
            mode="decode",
            channels=channels,
            kernel_size=4,
            dilation=1,
            max_tokens=tokens,
            max_seqs=B,
            max_state_slots=slots,
            max_speculative_tokens=W - 1,
            round_before_silu=True,
        )
        conv_plan = short_conv.plan(
            conv_caps,
            invocation=short_conv.invocation_from_tensors(
                x=conv_in,
                conv_weight=conv_w,
                conv_state=conv_state,
                out=conv_out,
                query_start_loc=qsl,
                state_slot_ids=slot_ids,
                state_is_fresh=is_fresh,
                num_accepted_tokens=accepted,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
            ),
        )
        conv = SimpleNamespace(
            plan=conv_plan,
            x=conv_in,
            conv_weight=conv_w,
            conv_bias=None,
            conv_state=conv_state,
            out=conv_out,
            query_start_loc=qsl,
            state_slot_ids=slot_ids,
            state_is_fresh=is_fresh,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        a_t = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.2
        b_t = torch.randn((tokens, H), dtype=torch.bfloat16, device=device) * 0.2
        state = (
            torch.randn((slots, H, 128, 128), dtype=torch.float32, device=device) * 0.1
        )
        state_indices = (
            torch.arange(1, B + 1, dtype=torch.int64, device=device)
            .unsqueeze(1)
            .repeat(1, W)
            .contiguous()
        )
        a_log = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
        dt_bias = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
        norm_w = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
        z_t = torch.randn((tokens, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        out = torch.full(
            (tokens, H, 128), float("nan"), dtype=torch.bfloat16, device=device
        )
        query = GdnQuery(
            gate_activation="silu",
            qk_l2norm=True,
            state_dtype="float32",
            key_heads=H,
            value_heads=H,
            max_seqs=B,
            max_tokens=tokens,
            state_index_columns=W,
            max_state_slots=slots,
            null_state_index=0,
            a_log_dtype="float32",
            dt_bias_dtype="float32",
            norm_weight_dtype="bfloat16",
            state_indices_dtype="int64",
            decay_mode="scalar_gdn",
        )
        assert not fv._use_parallel_scalar_gdn(query)
        binding = SimpleNamespace(
            plan=SimpleNamespace(query=query),
            a=a_t,
            g=a_t,
            b=b_t,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_indices,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            z=z_t,
            output=out,
            norm_weight=norm_w,
            delta_cache=torch.zeros(
                (slots, H, W, 128), dtype=torch.float32, device=device
            ),
            keys_cache=torch.zeros(
                (slots, H, W, 128), dtype=torch.float32, device=device
            ),
            decay_cache=torch.zeros((slots, H, W), dtype=torch.float32, device=device),
            q_norm_scratch=torch.zeros(
                (B, H, W, 128), dtype=torch.float32, device=device
            ),
        )
        fp = fv.plan_kda_fused_verify(
            query,
            conv_plan,
            conv_weight=conv_w,
            norm_weight=norm_w,
            conv_state=conv_state,
            decay_mode="scalar_gdn",
            round_normalized=True,
            record_width=W,
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, cache_dir=cache_dir / "s"
        ) as sess:
            sess.prepare(
                (
                    fp.request(
                        name="sgdn_fv",
                        prepare_call=lambda _s: PreparedCall(
                            run=lambda: None, output=out
                        ),
                    ),
                )
            )
            prep = fv.prepare_kda_fused_verify(
                binding, conv, plan=fp, decay_mode="scalar_gdn", round_normalized=True
            )
            conv_state.copy_(conv_state_init)
            out.fill_(float("nan"))
            fv.run_kda_fused_verify(prep, scale=128**-0.5, eps=1e-6)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and out.abs().sum().item() > 0
            eager_out = out.clone()
            eager_cs = conv_state.clone()

            g = torch.cuda.CUDAGraph()
            conv_state.copy_(conv_state_init)
            out.fill_(float("nan"))
            with torch.cuda.graph(g):
                fv.run_kda_fused_verify(prep, scale=128**-0.5, eps=1e-6)
            conv_state.copy_(conv_state_init)
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(conv_state, eager_cs)

        # 2. KDA (_FusedVerify)
        mixed_qkv = torch.empty_like(conv_in)
        raw_g = torch.randn((tokens, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        dt_bias_kda = torch.randn((H, 128), dtype=torch.float32, device=device) * 0.1
        norm_w_f32 = (
            1.0 + torch.randn((128,), dtype=torch.float32, device=device) * 0.05
        ).contiguous()
        state_idx_i32 = (
            torch.arange(1, B + 1, dtype=torch.int32, device=device)
            .unsqueeze(1)
            .repeat(1, W)
            .contiguous()
        )
        out_kda = torch.full(
            (tokens, H, 128), float("nan"), dtype=torch.bfloat16, device=device
        )
        gdn_caps = gdn.Caps(
            device=device,
            max_tokens=tokens,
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
        gdn_args = dict(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=b_t,
            z=z_t,
            A_log=a_log,
            dt_bias=dt_bias_kda,
            norm_weight=norm_w_f32,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=state_idx_i32,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out_kda,
            correction_cache=torch.empty(
                (slots, H, W, 128), dtype=torch.float32, device=device
            ),
            kg_cache=torch.empty(
                (slots, H, W, 256), dtype=torch.bfloat16, device=device
            ),
        )
        conv_args = dict(
            x=conv_in,
            conv_weight=conv_w,
            conv_state=conv_state,
            out=mixed_qkv,
            query_start_loc=qsl,
            state_slot_ids=slot_ids,
            state_is_fresh=is_fresh,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        gdn_plan = gdn.plan(
            gdn_caps, invocation=gdn.invocation_from_tensors(gdn_caps, **gdn_args)
        )
        c_plan2 = short_conv.plan(
            conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args)
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, cache_dir=cache_dir / "k"
        ) as sess:

            def _gpc(st):
                (sp,) = st.layout.scratch_specs()
                gdn_args["scratch"] = torch.empty(
                    sp.shape, dtype=sp.dtype, device=sp.device
                )
                b = st.bind_kda(**gdn_args)
                return PreparedCall(run=lambda: st.run(b), output=out_kda)

            def _cpc(st):
                conv_args["scratch"] = {
                    sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in c_plan2.scratch_specs()
                }
                b = st.bind(plan=c_plan2, **conv_args)
                return PreparedCall(run=lambda: st.run(b), output=mixed_qkv)

            with sess.prepare(
                (
                    gdn_plan.request(name="g", prepare_call=_gpc),
                    c_plan2.request(name="c", prepare_call=_cpc),
                )
            ):
                gb = gdn.bind_kda(gdn_plan, **gdn_args)
                cb = short_conv.bind(c_plan2, **conv_args)
                kda_prep = fv.prepare_kda_fused_verify(gb, cb)
                conv_state.copy_(conv_state_init)
                out_kda.fill_(float("nan"))
                fv.run_kda_fused_verify(kda_prep)
                torch.cuda.synchronize()
                assert torch.isfinite(out_kda).all() and out_kda.abs().sum().item() > 0
                eager_kda = out_kda.clone()
                eager_cs2 = conv_state.clone()

                g2 = torch.cuda.CUDAGraph()
                conv_state.copy_(conv_state_init)
                out_kda.fill_(float("nan"))
                with torch.cuda.graph(g2):
                    fv.run_kda_fused_verify(kda_prep)
                conv_state.copy_(conv_state_init)
                out_kda.fill_(float("nan"))
                g2.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_kda, eager_kda)
                assert torch.equal(conv_state, eager_cs2)

        # Verify STACK:0 and LDG.E.CONSTANT in compiled fused-verify cubins.
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) >= 2
        evict_cubins = 0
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
                if "LDG.E.CONSTANT" in sass and "desc[UR" in sass:
                    evict_cubins += 1
        assert evict_cubins >= 2
    finally:
        fv._compile_fused_verify.cache_clear()
        b12x_comp.clear_compile_cache()
