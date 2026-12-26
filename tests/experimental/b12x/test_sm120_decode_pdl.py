"""CPU contract and SM120 parity tests for consumer PDL."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import cuda.bindings.driver as cuda
from cuda.bindings import runtime as cudart
import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import from_dlpack
import pytest
import torch
import triton
import triton.language as tl

from b12x._lib.compiler import clear_compile_cache
from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import parse_pdl_env, sm120_consumer_pdl_enabled

from b12x.attention._shared.mla import kernel as mla_kernel

from b12x.attention._shared.mla.compressed_reference import (
    COMPRESSED_SPARSE_MLA_HEAD_DIM,
    COMPRESSED_SPARSE_MLA_NOPE_DIM,
    COMPRESSED_SPARSE_MLA_ROPE_DIM,
    pack_compressed_sparse_mla_kv_cache_reference,
)

from b12x.attention.compressed_sparse_mla._scratch import (
    B12XCompressedSparseMLAScratchCaps,
    _compressed_sparse_mla_scratch_layout,
    _materialize_compressed_sparse_mla_scratch,
)


from b12x.gemm.bf16_gemv._dual_tc import (
    compile_dual_tc_projection,
    dual_tc_flags_numel,
    dual_tc_scratch_numel,
)
from b12x.gemm.bf16_gemv._kernel import compile_projection

from b12x.gemm.bf16_gemv._tensor_core import (
    compile_tc_projection,
    tc_splitk_flags_bytes,
    tc_splitk_scratch_bytes,
)


from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    compile_mxfp8_tc_gemv,
    compile_mxfp8_tc_gemv_rope,
    mxfp8_tc_gemv_flags_bytes,
    mxfp8_tc_gemv_workspace_bytes,
)

from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
    compile_nvfp4_tc_gemv,
    nvfp4_tc_gemv_flags_bytes,
    nvfp4_tc_gemv_workspace_bytes,
)

from b12x.gemm.wo_projection._tc_gemv import (
    compile_grouped_woa_tc_gemv,
    wo_a16_tc_gemv_flags_bytes,
    wo_a16_tc_gemv_splitk_bytes,
)

from b12x.moe._shared.kernels.w4a8_compact_micro import (
    launch_w4a8_compact_micro,
    micro_scratch_nbytes,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, found SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _make_mxfp8_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build finite E4M3 weight bytes [n, k] and F8_128x4 UE8M0 scale bytes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mag = torch.randint(0, 120, (n, k), generator=gen, dtype=torch.uint8)
    sign = torch.randint(0, 2, (n, k), generator=gen, dtype=torch.uint8) << 7
    vals = (mag | sign).to(device)
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 32) + 3) // 4
    scales = torch.randint(
        122, 127, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    return vals, scales


def _make_nvfp4_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed E2M1 weight bytes [n, k//2] and F8_128x4 E4M3 scales."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vals = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 16) + 3) // 4
    scales = torch.randint(
        0x28, 0x44, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    gscale = torch.tensor([0.5], dtype=torch.float32, device=device)
    return vals, scales, gscale


def _make_mla_workspace(
    *, rows: int, heads: int, width: int, max_chunks: int, device: torch.device
):
    caps = B12XCompressedSparseMLAScratchCaps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        head_dim=COMPRESSED_SPARSE_MLA_HEAD_DIM,
        v_head_dim=COMPRESSED_SPARSE_MLA_HEAD_DIM,
        max_chunks_per_row=max_chunks,
        page_size=64,
    )
    layout = _compressed_sparse_mla_scratch_layout(caps)
    storage = torch.zeros(layout.nbytes, dtype=torch.uint8, device=device)
    return _materialize_compressed_sparse_mla_scratch(caps, storage, layout, None)


def _make_dsv4_mla_case(
    *,
    rows: int,
    heads: int,
    main_width: int,
    extra_width: int,
    device: torch.device,
    seed: int = 42,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.empty(
        (rows, heads, COMPRESSED_SPARSE_MLA_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    ).normal_(0.0, 0.25, generator=gen)

    def _pack(tokens: int):
        kn = torch.empty(
            (tokens, COMPRESSED_SPARSE_MLA_NOPE_DIM), dtype=torch.float32, device=device
        ).normal_(0.0, 0.3, generator=gen)
        kr = torch.empty(
            (tokens, COMPRESSED_SPARSE_MLA_ROPE_DIM), dtype=torch.float32, device=device
        ).normal_(0.0, 0.3, generator=gen)
        return pack_compressed_sparse_mla_kv_cache_reference(kn, kr, page_size=64)

    main_cache = _pack(max(main_width, 64))
    main_indices = torch.arange(main_width, dtype=torch.int32, device=device).repeat(
        rows, 1
    )
    extra_cache = _pack(max(extra_width, 64)) if extra_width > 0 else None
    extra_indices = (
        torch.arange(extra_width, dtype=torch.int32, device=device).repeat(rows, 1)
        if extra_width > 0
        else None
    )
    return q, main_cache, main_indices, extra_cache, extra_indices


def test_pdl_helper_gating_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_pdl_env(None) is None
    assert parse_pdl_env("1") is True
    assert parse_pdl_env("true") is True
    assert parse_pdl_env("0") is False
    assert parse_pdl_env("off") is False
    with pytest.raises(ValueError, match="Invalid boolean PDL toggle"):
        parse_pdl_env("garbage")

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert sm120_consumer_pdl_enabled(torch.device("cpu")) is False
    assert sm120_consumer_pdl_enabled("cpu") is False

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 90)
    assert sm120_consumer_pdl_enabled(0) is False

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_TEST_OP_PDL", raising=False)
    # Global helper defaults to opt-in (default=False); verified op families
    # explicitly pass default=True, and both respect global and per-op overrides.
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL") is False
    assert (
        sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL", default=True) is True
    )

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert (
        sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL", default=True) is False
    )

    monkeypatch.setenv("B12X_TEST_OP_PDL", "1")
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL") is True
    assert (
        sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL", default=True) is True
    )

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.setenv("B12X_TEST_OP_PDL", "0")
    assert sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL") is False
    assert (
        sm120_consumer_pdl_enabled(0, env_var="B12X_TEST_OP_PDL", default=True) is False
    )

    # Mixed-GPU safety: implicit current-device forms normalize to integer
    # ordinals via _normalize_cuda_device before invoking cached get_sm_version().
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_TEST_OP_PDL", raising=False)
    active_dev = [0]
    seen_devs: list[object] = []

    def _fake_sm(dev):
        seen_devs.append(dev)
        return 120 if dev == 0 else 90

    monkeypatch.setattr("b12x._lib.utils.device.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        "b12x._lib.utils.device.torch.cuda.current_device", lambda: active_dev[0]
    )
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", _fake_sm)
    for implicit in (None, "cuda", torch.device("cuda")):
        active_dev[0] = 0
        assert sm120_consumer_pdl_enabled(implicit, default=True) is True
        active_dev[0] = 1
        assert sm120_consumer_pdl_enabled(implicit, default=True) is False
    assert seen_devs == [0, 1, 0, 1, 0, 1]


def test_preparation_program_cache_isolates_pdl_env_toggles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggling PDL env vars produces distinct outer @program_cache(scope='preparation') entries."""
    from b12x.attention.compressed_sparse_mla._preparation import (
        compile_compressed_sparse_mla,
    )
    from b12x.attention.dsa_indexer._mxfp4_preparation import compile_fused_mxfp4
    from b12x.attention.sparse_mla._preparation import compile_sparse_mla
    from b12x.gemm.bf16_gemv._preparation import compile_gemv
    from b12x.gemm.blockscaled._preparation import compile_packed
    from b12x.gemm.hyperconnection_gate._preparation import compile_gate
    from b12x.moe.fused_moe._preparation import (
        compile_dynamic_route_plan,
        compile_fused_moe,
    )

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    for var in (
        "B12X_SM120_CONSUMER_PDL",
        "B12X_MXFP8_TC_GEMV_PDL",
        "B12X_NVFP4_TC_GEMV_PDL",
        "B12X_BF16_GEMV_PDL",
        "B12X_MLA_DECODE_PDL",
        "B12X_MLA_MERGE_PDL",
        "B12X_DSA_INDEXER_PDL",
        "B12X_W4A8_COMPACT_PDL",
    ):
        monkeypatch.delenv(var, raising=False)

    # (label, factory, args, env_var, default_on, multi_key)
    cases = [
        (
            "blockscaled_mxfp8",
            compile_packed,
            ({"q": 1}, {"c": 1}, None, None, 0, 188, (12, 0)),
            "B12X_MXFP8_TC_GEMV_PDL",
            False,
            True,
        ),
        (
            "blockscaled_nvfp4",
            compile_packed,
            ({"q": 2}, {"c": 2}, None, None, 0, 188, (12, 0)),
            "B12X_NVFP4_TC_GEMV_PDL",
            False,
            True,
        ),
        (
            "bf16_gemv",
            compile_gemv,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_BF16_GEMV_PDL",
            None,  # mixed: TC/Dual-TC default=True, SIMT/MMA _kernel default=False
            False,
        ),
        (
            "hyperconnection_gate",
            compile_gate,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_BF16_GEMV_PDL",
            None,  # mixed: TC delegates to default=True, fused/other default=False
            False,
        ),
        (
            "dsa_indexer_mxfp4",
            compile_fused_mxfp4,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_DSA_INDEXER_PDL",
            False,
            False,
        ),
        (
            "compressed_sparse_mla_decode",
            compile_compressed_sparse_mla,
            ({"q": 1}, {"c": 1}, 0),
            "B12X_MLA_DECODE_PDL",
            None,
            True,
        ),
        (
            "compressed_sparse_mla_merge",
            compile_compressed_sparse_mla,
            ({"q": 2}, {"c": 2}, 0),
            "B12X_MLA_MERGE_PDL",
            True,
            True,
        ),
        (
            "sparse_mla_decode",
            compile_sparse_mla,
            ("fake_caps", 0, True),
            "B12X_MLA_DECODE_PDL",
            None,
            True,
        ),
        (
            "sparse_mla_merge",
            compile_sparse_mla,
            ("fake_caps_2", 0, True),
            "B12X_MLA_MERGE_PDL",
            True,
            True,
        ),
    ]

    for label, factory, args, env_var, default_on, multi_key in cases:
        calls: list[object] = []

        def _stub(*_args, _calls=calls):
            token = object()
            _calls.append(token)
            return token

        with monkeypatch.context() as mp:
            mp.setattr(factory, "_function", _stub)
            with PreparationProgramCache().activate():
                entry_default = factory(*args)
                assert factory(*args) is entry_default, (
                    f"{label}: expected cache hit for default entry"
                )
                assert len(calls) == 1

                if default_on is None:
                    # Mixed family (bf16_gemv): unset has (True, False), while
                    # explicit 1 -> (True, True) and explicit 0 -> (False, False).
                    mp.setenv(env_var, "1")
                    entry_on = factory(*args)
                    assert entry_on is not entry_default
                    mp.setenv(env_var, "0")
                    entry_off = factory(*args)
                    assert entry_off is not entry_default and entry_off is not entry_on
                    mp.delenv(env_var, raising=False)
                    mp.setenv("B12X_SM120_CONSUMER_PDL", "0")
                    if multi_key:
                        entry_global_off = factory(*args)
                        assert entry_global_off not in (
                            entry_default,
                            entry_on,
                            entry_off,
                        )
                    else:
                        assert factory(*args) is entry_off
                    mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
                    assert factory(*args) is entry_on
                    assert len(calls) == (4 if multi_key else 3)
                    continue

                same_val = "1" if default_on else "0"
                flip_val = "0" if default_on else "1"

                mp.setenv(env_var, same_val)
                assert factory(*args) is entry_default, (
                    f"{label}: explicit {env_var}={same_val} should match SM120 default entry"
                )
                assert len(calls) == 1

                mp.setenv(env_var, flip_val)
                entry_op_flip = factory(*args)
                assert entry_op_flip is not entry_default, (
                    f"{label}: toggling {env_var}={flip_val} served stale cached preparation"
                )
                assert factory(*args) is entry_op_flip
                assert len(calls) == 2

                mp.delenv(env_var, raising=False)
                mp.setenv("B12X_SM120_CONSUMER_PDL", flip_val)
                entry_global_flip = factory(*args)
                assert entry_global_flip is not entry_default, (
                    f"{label}: global B12X_SM120_CONSUMER_PDL={flip_val} served stale default entry"
                )
                assert factory(*args) is entry_global_flip
                if multi_key:
                    assert entry_global_flip is not entry_op_flip
                    assert len(calls) == 3
                else:
                    assert entry_global_flip is entry_op_flip
                    assert len(calls) == 2

                mp.setenv("B12X_SM120_CONSUMER_PDL", same_val)
                if label in ("compressed_sparse_mla_merge", "sparse_mla_merge"):
                    # Sibling H24DecodeKernel (default=False) flips on global=1.
                    assert factory(*args) is not entry_default
                    mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
                assert factory(*args) is entry_default

    # compile_fused_moe combines default-ON B12X_W4A8_COMPACT_PDL (default=True)
    # with default-ON SM120 consumer PDL (default=True).
    moe_calls: list[object] = []
    moe_args = ({"q": 1}, {"c": 1}, {"w": 1}, (1, 1), 0)
    with monkeypatch.context() as mp:
        mp.setattr(
            compile_fused_moe,
            "_function",
            lambda *_a: moe_calls.append(object()) or moe_calls[-1],
        )
        with PreparationProgramCache().activate():
            entry_default = compile_fused_moe(*moe_args)
            assert compile_fused_moe(*moe_args) is entry_default
            mp.setenv("B12X_W4A8_COMPACT_PDL", "1")
            assert compile_fused_moe(*moe_args) is entry_default
            assert len(moe_calls) == 1

            mp.setenv("B12X_W4A8_COMPACT_PDL", "0")
            entry_compact_off = compile_fused_moe(*moe_args)
            assert entry_compact_off is not entry_default
            assert compile_fused_moe(*moe_args) is entry_compact_off
            assert len(moe_calls) == 2

            mp.delenv("B12X_W4A8_COMPACT_PDL", raising=False)
            mp.setenv("B12X_SM120_CONSUMER_PDL", "0")
            entry_global_off = compile_fused_moe(*moe_args)
            assert entry_global_off is not entry_default
            assert entry_global_off is not entry_compact_off
            assert compile_fused_moe(*moe_args) is entry_global_off
            assert len(moe_calls) == 3

            mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
            assert compile_fused_moe(*moe_args) is entry_default
            mp.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
            assert compile_fused_moe(*moe_args) is entry_default
            assert len(moe_calls) == 3

    # compile_dynamic_route_plan uses default-ON SM120 consumer PDL.
    route_calls: list[object] = []
    route_args = (
        {"num_experts": 64, "tile_m": 16, "ids_dtype": "int32", "use_pdl": True},
        0,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            compile_dynamic_route_plan,
            "_function",
            lambda *_a: route_calls.append(object()) or route_calls[-1],
        )
        with PreparationProgramCache().activate():
            entry_default = compile_dynamic_route_plan(*route_args)
            assert compile_dynamic_route_plan(*route_args) is entry_default
            mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
            assert compile_dynamic_route_plan(*route_args) is entry_default
            assert len(route_calls) == 1

            mp.setenv("B12X_SM120_CONSUMER_PDL", "0")
            entry_off = compile_dynamic_route_plan(*route_args)
            assert entry_off is not entry_default
            assert compile_dynamic_route_plan(*route_args) is entry_off
            assert len(route_calls) == 2

            mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
            assert compile_dynamic_route_plan(*route_args) is entry_default
            assert len(route_calls) == 2


def test_pdl_ast_contract_all_decode_kernels() -> None:
    """Every consumer-PDL decode kernel file must wire use_pdl= and place wait before loops."""
    b12x_root = Path(inspect.getfile(mla_kernel)).parents[3]
    targets = [
        b12x_root / "gemm" / "blockscaled" / "_mxfp8_tc_gemv.py",
        b12x_root / "gemm" / "blockscaled" / "_nvfp4_tc_gemv.py",
        b12x_root / "gemm" / "wo_projection" / "_tc_gemv.py",
        b12x_root / "gemm" / "bf16_gemv" / "_tensor_core.py",
        b12x_root / "gemm" / "bf16_gemv" / "_dual_tc.py",
        b12x_root / "gemm" / "bf16_gemv" / "_kernel.py",
        b12x_root / "attention" / "_shared" / "mla" / "kernel.py",
        b12x_root / "attention" / "_shared" / "mla" / "merge.py",
        b12x_root / "moe" / "_shared" / "kernels" / "dynamic" / "kernel.py",
        b12x_root / "moe" / "_shared" / "kernels" / "w4a8_compact_projection.py",
    ]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        has_use_pdl_kw = any(
            isinstance(node, ast.keyword) and node.arg == "use_pdl"
            for node in ast.walk(tree)
        )
        has_gdc_wait = any(
            isinstance(node, ast.Attribute) and node.attr == "griddepcontrol_wait"
            for node in ast.walk(tree)
        )
        assert has_use_pdl_kw, f"{path.name}: missing use_pdl= launch keyword"
        assert has_gdc_wait, f"{path.name}: missing griddepcontrol_wait()"

        # Never guard griddepcontrol_wait() inside a mainloop (which can both
        # race weight/scale loads and be skipped when loop trip count is 0).
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.While)):
                wait_in_loop = any(
                    isinstance(child, ast.Attribute)
                    and child.attr == "griddepcontrol_wait"
                    for child in ast.walk(node)
                )
                assert not wait_in_loop, (
                    f"{path.name}:{node.lineno}: griddepcontrol_wait() must not sit inside a loop"
                )


def test_mxfp8_tc_gemv_no_global_loads_before_pdl_wait_ast() -> None:
    """MXFP8MultiRowTCGemvKernel waits before all unguarded loads; pre-wait loads are
    strictly weight/scale prefetches gated on self.rhs_prefetch_ready."""
    from b12x.gemm.blockscaled._epilogues import prepare_tc_gemv_rope
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        MXFP8MultiRowTCGemvKernel,
        compile_mxfp8_tc_gemv,
        compile_mxfp8_tc_gemv_rope,
    )
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery
    from b12x.gemm.wo_projection._preparation import compile_a16_wo_b
    from b12x.gemm.wo_projection._tuning import WoProjectionQuery

    assert (
        inspect.signature(MXFP8MultiRowTCGemvKernel.__init__)
        .parameters["rhs_prefetch_ready"]
        .default
        is False
    )
    assert (
        inspect.signature(compile_mxfp8_tc_gemv)
        .parameters["rhs_prefetch_ready"]
        .default
        is False
    )
    assert (
        inspect.signature(compile_mxfp8_tc_gemv_rope)
        .parameters["rhs_prefetch_ready"]
        .default
        is False
    )
    assert (
        inspect.signature(compile_a16_wo_b).parameters["rhs_prefetch_ready"].default
        is False
    )
    assert (
        inspect.signature(prepare_tc_gemv_rope).parameters["rhs_prefetch_ready"].default
        is None
    )
    assert BlockscaledQuery.__dataclass_fields__["rhs_prefetch_ready"].default is False
    assert WoProjectionQuery.__dataclass_fields__["rhs_prefetch_ready"].default is False
    assert (
        MXFP8MultiRowTCGemvKernel(
            16, 128, 128, 1, use_pdl=False, rhs_prefetch_ready=True
        ).rhs_prefetch_ready
        is False
    )
    assert (
        MXFP8MultiRowTCGemvKernel(
            16, 128, 128, 1, use_pdl=True, rhs_prefetch_ready=True
        ).rhs_prefetch_ready
        is True
    )
    with pytest.raises(TypeError, match="rhs_prefetch_ready must be a boolean"):
        MXFP8MultiRowTCGemvKernel(
            16,
            128,
            128,
            1,
            use_pdl=True,
            rhs_prefetch_ready="False",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="rhs_prefetch_ready must be a boolean"):
        compile_mxfp8_tc_gemv(
            0,
            16,
            128,
            128,
            8,
            1,
            4,
            16,
            use_pdl=True,
            rhs_prefetch_ready="False",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="rhs_prefetch_ready must be a boolean"):
        compile_mxfp8_tc_gemv_rope(
            0,
            128,
            128,
            128,
            8,
            1,
            4,
            16,
            use_pdl=True,
            rhs_prefetch_ready=1,  # type: ignore[arg-type]
        )

    b12x_root = Path(inspect.getfile(mla_kernel)).parents[3]
    path = b12x_root / "gemm" / "blockscaled" / "_mxfp8_tc_gemv.py"
    tree = ast.parse(path.read_text(), filename=str(path))

    kernel_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "MXFP8MultiRowTCGemvKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    kernel_fn = item
                    break
    assert kernel_fn is not None, "MXFP8MultiRowTCGemvKernel.kernel not found"

    rhs_prefetch_load_names = {
        "_load_weight_v8_u32",
        "_load_weight_v8_u32_checked",
        "_load_u8",
    }
    global_load_names = {
        "_load_weight_v8_u32",
        "_load_weight_v8_u32_checked",
        "_load_weight_v4_u32",
        "_load_u8",
        "_load_v4_u32",
        "_ld_global_u8",
        "_ld_global_nc_u8",
        "_ld_global_evict_v4_u32",
        "_ld_global_nc_evict_v4_u32_ro",
        "_ld_global_evict_v8_u32",
        "_ld_global_nc_evict_v8_u32",
        "_ld_global_nc_v4_u32_ro",
        "ld_global_v4_u32",
        "ld_global_cs_v4_u32",
        "ld_global_nc_v4_u32",
    }

    def _call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return ""

    # Locate the top-level `if cutlass.const_expr(self.n_tiles == 1):` split and check
    # both branches independently: unguarded global loads must follow wait, and any
    # pre-wait loads must sit inside a self.rhs_prefetch_ready guard and only read
    # immutable weights/scales (never activations).
    n_tiles_if = None
    for stmt in kernel_fn.body:
        if isinstance(stmt, ast.If) and "n_tiles == 1" in ast.unparse(stmt.test):
            n_tiles_if = stmt
            break
    assert n_tiles_if is not None, "n_tiles == 1 branch not found in MXFP8 kernel"

    for branch_name, stmts in (
        ("n_tiles==1", n_tiles_if.body),
        ("n_tiles==2", n_tiles_if.orelse),
    ):
        wait_lines: list[int] = []
        unguarded_load_lines: list[int] = []
        prefetch_lines: list[int] = []
        prefetch_blocks = 0
        for stmt in stmts:
            if isinstance(stmt, ast.If) and "self.rhs_prefetch_ready" in ast.unparse(
                stmt.test
            ):
                prefetch_blocks += 1
                prefetch_lines.append(stmt.lineno)
                assert not stmt.orelse, (
                    f"MXFP8MultiRowTCGemvKernel ({branch_name}) rhs_prefetch_ready block must not have else"
                )
                cond = stmt.test
                if (
                    isinstance(cond, ast.Call)
                    and _call_name(cond) == "const_expr"
                    and len(cond.args) == 1
                ):
                    cond = cond.args[0]
                assert isinstance(cond, ast.BoolOp) and isinstance(cond.op, ast.And), (
                    f"MXFP8MultiRowTCGemvKernel ({branch_name}) pre-wait guard must be a conjunction: "
                    f"{ast.unparse(stmt.test)}"
                )
                conjuncts = {ast.unparse(v) for v in cond.values}
                assert "self.use_pdl" in conjuncts, (
                    f"MXFP8MultiRowTCGemvKernel ({branch_name}) pre-wait guard must positively require "
                    f"self.use_pdl: {ast.unparse(stmt.test)}"
                )
                assert "self.rhs_prefetch_ready" in conjuncts, (
                    f"MXFP8MultiRowTCGemvKernel ({branch_name}) pre-wait guard must positively require "
                    f"self.rhs_prefetch_ready: {ast.unparse(stmt.test)}"
                )
                forbidden_pre_wait_names = {
                    "x",
                    "x_base",
                    "x_ptr0",
                    "out",
                    "out_base",
                    "cos_sin",
                    "scratch",
                    "flags",
                }
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call):
                        cname = _call_name(sub)
                        if cname in global_load_names:
                            assert cname in rhs_prefetch_load_names, (
                                f"MXFP8MultiRowTCGemvKernel ({branch_name}) pre-wait rhs_prefetch_ready "
                                f"block issued non-RHS load {cname} at line {sub.lineno}"
                            )
                            arg_names = {
                                node.id
                                for arg in sub.args
                                for node in ast.walk(arg)
                                if isinstance(node, ast.Name)
                            }
                            assert not (arg_names & forbidden_pre_wait_names), (
                                f"MXFP8MultiRowTCGemvKernel ({branch_name}) pre-wait load {cname} "
                                f"referenced non-RHS operand(s) {sorted(arg_names & forbidden_pre_wait_names)} "
                                f"at line {sub.lineno}"
                            )
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    cname = _call_name(sub)
                    if cname == "griddepcontrol_wait":
                        wait_lines.append(sub.lineno)
                    elif cname in global_load_names:
                        unguarded_load_lines.append(sub.lineno)
        assert wait_lines, (
            f"MXFP8MultiRowTCGemvKernel ({branch_name}) missing griddepcontrol_wait"
        )
        assert unguarded_load_lines, (
            f"MXFP8MultiRowTCGemvKernel ({branch_name}) found no global loads"
        )
        assert min(wait_lines) < min(unguarded_load_lines), (
            f"MXFP8MultiRowTCGemvKernel ({branch_name}) loads global memory at line "
            f"{min(unguarded_load_lines)} before griddepcontrol_wait at line {min(wait_lines)}"
        )
        if branch_name == "n_tiles==1":
            assert prefetch_blocks == 1, (
                "MXFP8MultiRowTCGemvKernel (n_tiles==1) missing pre-wait rhs_prefetch_ready block"
            )
            assert max(prefetch_lines) < min(wait_lines), (
                f"MXFP8MultiRowTCGemvKernel ({branch_name}) rhs_prefetch_ready block at line "
                f"{max(prefetch_lines)} must precede griddepcontrol_wait at line {min(wait_lines)}"
            )
        else:
            assert prefetch_blocks == 0, (
                f"MXFP8MultiRowTCGemvKernel ({branch_name}) unexpectedly has "
                f"{prefetch_blocks} pre-wait rhs_prefetch_ready block(s)"
            )


def test_pdl_producer_launch_dependents_contract() -> None:
    """Each promoted decode producer kernel class must emit griddepcontrol_launch_dependents()."""
    b12x_root = Path(inspect.getfile(mla_kernel)).parents[3]
    producer_classes = [
        (
            b12x_root / "attention" / "paged_decode" / "_kv_write.py",
            ("PagedKVWriteKernel",),
        ),
        (
            b12x_root / "attention" / "_shared" / "mla" / "merge.py",
            ("SparseMLASplitDecodeMergeKernel", "SparseMLASplitDecodeSinkMergeKernel"),
        ),
        (
            b12x_root / "gemm" / "bf16_gemv" / "_dual_tc.py",
            ("DualBf16TCGemvKernel",),
        ),
        (
            b12x_root / "gemm" / "bf16_gemv" / "_kernel.py",
            ("SmallNGemvKernel", "Bf16GemmKernel"),
        ),
        (
            b12x_root / "gemm" / "bf16_gemv" / "_tensor_core.py",
            ("TensorCoreGemvKernel",),
        ),
        (
            b12x_root / "gemm" / "wo_projection" / "_tc_gemv.py",
            ("GroupedWoaTCGemvKernel",),
        ),
    ]
    for path, expected_classes in producer_classes:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = {
            node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
        }
        for cls_name in expected_classes:
            cls_node = classes.get(cls_name)
            assert cls_node is not None, f"{path.name}: missing class {cls_name}"
            kernel_fn = next(
                (
                    n
                    for n in cls_node.body
                    if isinstance(n, ast.FunctionDef) and n.name == "kernel"
                ),
                None,
            )
            assert kernel_fn is not None, f"{path.name}:{cls_name}: missing kernel()"
            launch_lines = [
                n.lineno
                for n in ast.walk(kernel_fn)
                if isinstance(n, ast.Attribute)
                and n.attr == "griddepcontrol_launch_dependents"
            ]
            assert launch_lines, (
                f"{path.name}:{cls_name}.kernel: missing griddepcontrol_launch_dependents()"
            )
            # For epilogue-signaling producers, verify launch_dependents sits in
            # the tail of kernel() (after the midpoint / mainloop body).
            if cls_name in {
                "PagedKVWriteKernel",
                "DualBf16TCGemvKernel",
                "SmallNGemvKernel",
                "Bf16GemmKernel",
            }:
                body_start = kernel_fn.body[0].lineno
                body_end = kernel_fn.end_lineno or kernel_fn.body[-1].lineno
                midpoint = (body_start + body_end) // 2
                assert max(launch_lines) >= midpoint, (
                    f"{path.name}:{cls_name}.kernel: griddepcontrol_launch_dependents() "
                    f"at line {max(launch_lines)} precedes epilogue midpoint {midpoint}"
                )


def test_grouped_woa_tc_gemv_splitk_pdl_release_scoped_to_last_cta_cpu() -> None:
    """GroupedWoaTCGemvKernel must scope split-K PDL release strictly to the last-arriving CTA."""
    import textwrap

    from b12x.gemm.wo_projection import _tc_gemv

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(_tc_gemv.GroupedWoaTCGemvKernel.kernel))
    )
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    def _find_launch_ifs(stmts: list[ast.stmt]) -> list[ast.If]:
        hits: list[ast.If] = []
        for stmt in stmts:
            if isinstance(stmt, ast.If) and any(
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Call)
                and isinstance(s.value.func, ast.Attribute)
                and s.value.func.attr == "griddepcontrol_launch_dependents"
                for s in stmt.body
            ):
                hits.append(stmt)
        return hits

    # No trailing top-level launch_dependents after the split_k / use_dsmem / else epilogue.
    assert not _find_launch_ifs(fn.body), (
        "GroupedWoaTCGemvKernel must not emit launch_dependents unconditionally outside the epilogue branches"
    )

    split_dispatch = next(
        (
            stmt
            for stmt in fn.body
            if isinstance(stmt, ast.If)
            and "self.split_k == 1" in ast.unparse(stmt.test)
        ),
        None,
    )
    assert split_dispatch is not None
    assert len(split_dispatch.orelse) == 1 and isinstance(
        split_dispatch.orelse[0], ast.If
    )
    dsmem_if = split_dispatch.orelse[0]
    assert "self.use_dsmem" in ast.unparse(dsmem_if.test)
    splitk_else = dsmem_if.orelse

    # 1. split_k == 1 branch ends with use_pdl-guarded sync_threads + launch_dependents.
    sk1_launches = _find_launch_ifs(split_dispatch.body)
    assert len(sk1_launches) == 1
    assert "self.use_pdl" in ast.unparse(sk1_launches[0].test)
    assert any("sync_threads" in ast.unparse(s) for s in sk1_launches[0].body)

    # 2. use_dsmem branch emits use_pdl-guarded launch_dependents strictly after cluster_wait().
    dsmem_launches = _find_launch_ifs(dsmem_if.body)
    assert len(dsmem_launches) == 1
    assert "self.use_pdl" in ast.unparse(dsmem_launches[0].test)
    cluster_wait_lines = [
        n.lineno
        for n in ast.walk(dsmem_if)
        if isinstance(n, ast.Attribute) and n.attr == "cluster_wait"
    ]
    assert cluster_wait_lines and dsmem_launches[0].lineno > max(cluster_wait_lines)

    # 3. Global-scratch split-K else branch emits launch_dependents strictly inside
    #    the last-CTA branch after the flag release store.
    assert not _find_launch_ifs(splitk_else)
    last_cta_ifs = [
        stmt
        for stmt in splitk_else
        if isinstance(stmt, ast.If)
        and (
            "last_flag" in ast.unparse(stmt.test)
            or "partials[Int32(0)]" in ast.unparse(stmt.test)
        )
    ]
    assert len(last_cta_ifs) == 1
    last_launches = _find_launch_ifs(last_cta_ifs[0].body)
    assert len(last_launches) == 1
    assert "self.use_pdl" in ast.unparse(last_launches[0].test)
    flag_reset_lines = [
        n.lineno
        for n in ast.walk(last_cta_ifs[0])
        if isinstance(n, ast.Name) and n.id == "_st_global_release_u32"
    ]
    assert flag_reset_lines and last_launches[0].lineno > max(flag_reset_lines)

    # Total launch_dependents sites in kernel() must be exactly 3.
    total_launches = sum(
        1
        for n in ast.walk(fn)
        if isinstance(n, ast.Attribute) and n.attr == "griddepcontrol_launch_dependents"
    )
    assert total_launches == 3

    # Compile spec version must be at least 16 to invalidate pre-fix cached cubins.
    import re

    compile_src = inspect.getsource(_tc_gemv._compile_grouped_woa_tc_gemv_cached)
    version_match = re.search(
        r'"gemm\.wo_projection\.grouped_woa_tc_gemv",\s*(\d+),', compile_src
    )
    assert version_match is not None and int(version_match.group(1)) >= 16


@torch.inference_mode()
def test_pdl_0ulp_parity_decode_gemm_kernels() -> None:
    """Every consumer-PDL decode GEMM kernel is 0-ULP bit-exact with use_pdl=True vs False."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 1. MXFP8MultiRowTCGemvKernel (split_k=1 and split_k=2)
    for n, k, sk in ((5120, 2048, 1), (2112, 5120, 2)):
        m = 8
        x = (torch.randn((m, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        w, s = _make_mxfp8_weight(n, k, device, seed=10 + sk)
        sc = (
            torch.empty(
                mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4,
                dtype=torch.float32,
                device=device,
            )
            if sk > 1
            else None
        )
        fl = (
            torch.zeros(
                mxfp8_tc_gemv_flags_bytes(n, sk) // 4,
                dtype=torch.uint32,
                device=device,
            )
            if sk > 1
            else None
        )
        out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
            x, w, s, out_off, sc, fl, None
        )
        compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=True)(
            x, w, s, out_on, sc, fl, None
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 2. MXFP8MultiRowTCGemvKernel fused RoPE
    m, n, k, sk = 8, 1024, 5120, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w, s = _make_mxfp8_weight(n, k, device, seed=19)
    cos_sin = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
        x, w, s, out_off, cos_sin, sc, fl, None
    )
    compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=True)(
        x, w, s, out_on, cos_sin, sc, fl, None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 3. NVFP4MultiRowTCGemvKernel
    m, n, k, sk = 8, 2048, 5120, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w, s, gs = _make_nvfp4_weight(n, k, device, seed=21)
    sc = torch.empty(
        nvfp4_tc_gemv_workspace_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        nvfp4_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
        x, w, s, gs, out_off, sc, fl, None
    )
    compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, use_pdl=True)(
        x, w, s, gs, out_on, sc, fl, None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 4. GroupedWoaTCGemvKernel (plain + inv-RoPE)
    m, groups, rank, width, sk = 8, 2, 1024, 4096, 2
    src = (torch.randn((m, groups, width), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=25)
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs_cache = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, sk) // 4,
        dtype=torch.uint32,
        device=device,
    )
    for inv_rope in (False, True):
        out_off = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        out_on = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            sk,
            4,
            fuse_inv_rope=inv_rope,
            use_pdl=False,
        )(src, pos, cs_cache, wa, sa, out_off, sc, fl, None)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            sk,
            4,
            fuse_inv_rope=inv_rope,
            use_pdl=True,
        )(src, pos, cs_cache, wa, sa, out_on, sc, fl, None)
        torch.cuda.synchronize(device)
        assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    # 5. TensorCoreGemvKernel + DualBf16TCGemvKernel
    m, n, k, sk = 8, 384, 5120, 4
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wb = (torch.randn((n, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_off = torch.empty((m, n), dtype=torch.float32, device=device)
    out_on = torch.empty((m, n), dtype=torch.float32, device=device)
    compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=False)(
        x, wb, out_off, scratch=sc, flags=fl
    )
    compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=True)(
        x, wb, out_on, scratch=sc, flags=fl
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint32), out_off.view(torch.uint32))

    n_a, n_b = 512, 384
    w_a = (torch.randn((n_a, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_b = (torch.randn((n_b, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc_d = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, sk), dtype=torch.float32, device=device
    )
    fl_d = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    oa_off = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob_off = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oa_on, ob_on = torch.empty_like(oa_off), torch.empty_like(ob_off)
    compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=False)(
        x, w_a, w_b, oa_off, ob_off, scratch=sc_d, flags=fl_d
    )
    compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=True)(
        x, w_a, w_b, oa_on, ob_on, scratch=sc_d, flags=fl_d
    )
    torch.cuda.synchronize(device)
    assert torch.equal(oa_on.view(torch.uint16), oa_off.view(torch.uint16))
    assert torch.equal(ob_on.view(torch.uint32), ob_off.view(torch.uint32))


@torch.inference_mode()
def test_pdl_0ulp_parity_mla_and_w4a8_moe(monkeypatch: pytest.MonkeyPatch) -> None:
    """UnifiedDecodeKernel + Merge and W4A8CompactMicro are 0-ULP bit-exact with PDL ON vs OFF."""
    device = _require_sm120()
    rows, heads = 4, 16
    q, mc, mi, ec, ei = _make_dsv4_mla_case(
        rows=rows, heads=heads, main_width=128, extra_width=256, device=device, seed=31
    )
    ml = torch.tensor([128, 96, 64, 128], dtype=torch.int32, device=device)
    el = torch.tensor([256, 128, 64, 192], dtype=torch.int32, device=device)
    ws = _make_mla_workspace(
        rows=rows, heads=heads, width=384, max_chunks=8, device=device
    )
    out_off = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    out_on = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)

    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "0")
    monkeypatch.setenv("B12X_MLA_MERGE_PDL", "0")
    mla_kernel.run_unified_decode(
        q_all=q,
        swa_k_cache=mc,
        swa_indices=mi,
        swa_topk_lengths=ml,
        indexed_k_cache=ec,
        indexed_indices=ei,
        indexed_topk_lengths=el,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        forced_num_splits=4,
        out=out_off,
    )

    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "1")
    monkeypatch.setenv("B12X_MLA_MERGE_PDL", "1")
    mla_kernel.run_unified_decode(
        q_all=q,
        swa_k_cache=mc,
        swa_indices=mi,
        swa_topk_lengths=ml,
        indexed_k_cache=ec,
        indexed_indices=ei,
        indexed_topk_lengths=el,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        forced_num_splits=4,
        out=out_on,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))

    from tests.experimental.b12x.moe.test_w4a8_compact_coalesced import _make_experts

    m, k, n, top_k, num_experts = 8, 5120, 576, 6, 32
    experts, *_ = _make_experts(
        device,
        num_experts=num_experts,
        hidden_size=k,
        intermediate_size=n,
        csf=False,
        seed=44,
    )
    impl = experts._impl
    rep = impl.representation.value
    gen = torch.Generator(device="cpu").manual_seed(45)
    a = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.randint(
        0, num_experts, (m, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    ids[-1, :] = -1
    weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    scratch = torch.empty(
        micro_scratch_nbytes(m, k, n, top_k), dtype=torch.uint8, device=device
    )
    moe_off = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    moe_on = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=rep.w13_sfb,
        w2=rep.w2_rp,
        w2_scales=rep.w2_sfb,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=m,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        coalesced=True,
    )
    launch_w4a8_compact_micro(**common, output=moe_off, use_pdl=False)
    launch_w4a8_compact_micro(**common, output=moe_on, use_pdl=True)
    torch.cuda.synchronize(device)
    assert torch.equal(moe_on.view(torch.uint16), moe_off.view(torch.uint16))


@torch.inference_mode()
def test_pdl_same_stream_weight_and_scale_producer_raw_safety() -> None:
    """Consumer PDL must wait before reading weights, scales, or global_scale produced on the same stream."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(2027)

    # NVFP4 kwarp (n_per_cta=16) and nwarp (n_per_cta=64): mutate w, s, gs, x
    # via GPU kernels on the same stream immediately before consumer-PDL GEMV.
    for n_per_cta in (16, 64):
        m, n, k, sk = 8, 2048, 5120, 2
        x_src = (torch.randn((m, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        w_src, s_src, gs_src = _make_nvfp4_weight(n, k, device, seed=70 + n_per_cta)
        x = torch.zeros_like(x_src)
        w = torch.zeros_like(w_src)
        s = torch.zeros_like(s_src)
        gs = torch.zeros_like(gs_src)
        sc = torch.empty(
            nvfp4_tc_gemv_workspace_bytes(m, n, sk) // 4,
            dtype=torch.float32,
            device=device,
        )
        fl = torch.zeros(
            nvfp4_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
        )
        out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_on = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        fn_off = compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta=n_per_cta, use_pdl=False
        )
        fn_on = compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta=n_per_cta, use_pdl=True
        )
        # Warmup outside measurement
        fn_off(x_src, w_src, s_src, gs_src, out_off, sc, fl, None)
        fn_on(x_src, w_src, s_src, gs_src, out_on, sc, fl, None)
        torch.cuda.synchronize(device)

        # Back-to-back producer writes on same stream immediately before use_pdl=True
        for it in range(16):
            x.zero_()
            w.zero_()
            s.zero_()
            gs.zero_()
            x.copy_(x_src)
            w.copy_(w_src)
            s.copy_(s_src)
            gs.fill_(0.25 + 0.05 * it)
            fn_on(x, w, s, gs, out_on, sc, fl, None)
            fn_off(x, w, s, gs, out_off, sc, fl, None)
            torch.cuda.synchronize(device)
            assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16))


@dsl_user_op
def _pdl_test_nanosleep_u32(ns: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _SlowPdlProducerKernel:
    """Primary kernel that releases dependents early, sleeps, then writes consumer inputs."""

    @cute.jit
    def __call__(
        self,
        dst_bf16: cute.Tensor,
        src_bf16: cute.Tensor,
        dst_f32: cute.Tensor,
        src_f32: cute.Tensor,
        n_bf16: Int32,
        n_f32: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (cutlass.max(n_bf16, n_f32) + Int32(255)) // Int32(256)
        self.kernel(dst_bf16, src_bf16, dst_f32, src_f32, n_bf16, n_f32).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst_bf16: cute.Tensor,
        src_bf16: cute.Tensor,
        dst_f32: cute.Tensor,
        src_f32: cute.Tensor,
        n_bf16: Int32,
        n_f32: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(8):
            _pdl_test_nanosleep_u32(Int32(1_000_000))
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        if idx < n_bf16:
            dst_bf16[idx] = src_bf16[idx]
        if idx < n_f32:
            dst_f32[idx] = src_f32[idx]


def _find_cuobjdump() -> str | None:
    found = shutil.which("cuobjdump")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/cuobjdump",):
        if Path(candidate).is_file():
            return candidate
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/cuobjdump"
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return None


def _extract_em_cuda_cubins(path: Path) -> list[bytes]:
    data = path.read_bytes()
    cubins: list[bytes] = []
    pos = 1
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 64 <= len(data) and struct.unpack_from("<H", data, idx + 18)[0] == 190:
            e_phoff, e_shoff = struct.unpack_from("<QQ", data, idx + 32)
            e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(
                "<HHHH", data, idx + 54
            )
            size = 64
            if e_shoff and e_shnum:
                size = max(size, e_shoff + e_shentsize * e_shnum)
                for s in range(e_shnum):
                    off = idx + e_shoff + s * e_shentsize
                    if off + 40 <= len(data):
                        sh_type = struct.unpack_from("<I", data, off + 4)[0]
                        sh_off, sh_sz = struct.unpack_from("<QQ", data, off + 24)
                        if sh_type != 8:
                            size = max(size, sh_off + sh_sz)
            if e_phoff and e_phnum:
                size = max(size, e_phoff + e_phentsize * e_phnum)
                for p in range(e_phnum):
                    off = idx + e_phoff + p * e_phentsize
                    if off + 40 <= len(data):
                        p_off, _, _, p_filesz = struct.unpack_from(
                            "<QQQQ", data, off + 8
                        )
                        size = max(size, p_off + p_filesz)
            end = min(len(data), idx + size)
            cubins.append(data[idx:end])
            pos = end
    return cubins


@torch.inference_mode()
def test_pdl_cuda_graph_early_release_producer_raw_safety() -> None:
    """CUDA Graph early-releasing PDL producer -> consumer GEMVs must have 0 stale reads."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(2028)

    producer = _SlowPdlProducerKernel()
    dummy_bf16 = torch.zeros(256, dtype=torch.bfloat16, device=device)
    dummy_f32 = torch.zeros(16, dtype=torch.float32, device=device)
    compiled_prod = cute.compile(
        producer,
        from_dlpack(dummy_bf16, assumed_align=16),
        from_dlpack(dummy_bf16, assumed_align=16),
        from_dlpack(dummy_f32, assumed_align=4),
        from_dlpack(dummy_f32, assumed_align=4),
        Int32(256),
        Int32(16),
        current_cuda_stream(),
    )

    def _run_graph_check(
        dst_bf16: torch.Tensor,
        src_bf16: torch.Tensor,
        dst_f32: torch.Tensor,
        src_f32: torch.Tensor,
        run_consumer,
        out_actual: torch.Tensor,
        out_ref: torch.Tensor,
    ) -> None:
        d_b = from_dlpack(dst_bf16.view(-1), assumed_align=16)
        s_b = from_dlpack(src_bf16.view(-1), assumed_align=16)
        d_f = from_dlpack(dst_f32.view(-1), assumed_align=4)
        s_f = from_dlpack(src_f32.view(-1), assumed_align=4)
        nb = Int32(dst_bf16.numel())
        nf = Int32(dst_f32.numel())
        compiled_prod(d_b, s_b, d_f, s_f, nb, nf, current_cuda_stream())
        run_consumer()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                compiled_prod(d_b, s_b, d_f, s_f, nb, nf, current_cuda_stream())
                run_consumer()
            for _ in range(3):
                dst_bf16.zero_()
                dst_f32.zero_()
                out_actual.fill_(float("nan"))
                torch.cuda.synchronize(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert float(out_actual.abs().max().item()) > 0.0
                view_dt = (
                    torch.uint16 if out_actual.dtype == torch.bfloat16 else torch.uint32
                )
                assert torch.equal(out_actual.view(view_dt), out_ref.view(view_dt)), (
                    "CUDA Graph PDL RAW mismatch against non-PDL reference"
                )
        finally:
            graph.reset()

    # 1. NVFP4MultiRowTCGemvKernel (n_per_cta=64 nwarp and n_per_cta=16 kwarp)
    #    Producer writes BOTH x and global_scale after releasing dependents.
    for n_per_cta in (64, 16):
        m, n, k, sk = 8, 2048, 5120, 2
        x_src = (torch.randn((m, k), generator=gen) * 0.25 + 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        w, s, gs_src = _make_nvfp4_weight(n, k, device, seed=80 + n_per_cta)
        x = torch.zeros_like(x_src)
        gs = torch.zeros_like(gs_src)
        sc = torch.empty(
            nvfp4_tc_gemv_workspace_bytes(m, n, sk) // 4,
            dtype=torch.float32,
            device=device,
        )
        fl = torch.zeros(
            nvfp4_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
        )
        out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_pdl = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta=n_per_cta, use_pdl=False
        )(x_src, w, s, gs_src, out_ref, sc, fl, None)
        fn_pdl = compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta=n_per_cta, use_pdl=True
        )
        _run_graph_check(
            x,
            x_src,
            gs,
            gs_src,
            lambda fn=fn_pdl, x=x, w=w, s=s, gs=gs, out=out_pdl, sc=sc, fl=fl: fn(
                x, w, s, gs, out, sc, fl, None
            ),
            out_pdl,
            out_ref,
        )

    # 2. MXFP8MultiRowTCGemvKernel (plain + fused RoPE writing x and cos_sin)
    m, n, k, sk = 8, 1024, 5120, 2
    x_src = (torch.randn((m, k), generator=gen) * 0.25 + 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    w, s = _make_mxfp8_weight(n, k, device, seed=91)
    cs_src = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    x = torch.zeros_like(x_src)
    cs = torch.zeros_like(cs_src)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_pdl = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
        x_src, w, s, out_ref, cs_src, sc, fl, None
    )
    fn_mx = compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=True)
    _run_graph_check(
        x,
        x_src,
        cs,
        cs_src,
        lambda: fn_mx(x, w, s, out_pdl, cs, sc, fl, None),
        out_pdl,
        out_ref,
    )

    # 3. BF16 TensorCoreGemvKernel (writing x)
    m, n, k, sk = 8, 384, 5120, 4
    x_src = (torch.randn((m, k), generator=gen) * 0.25 + 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    wb = (torch.randn((n, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    x = torch.zeros_like(x_src)
    sc = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.float32, device=device)
    out_pdl = torch.empty((m, n), dtype=torch.float32, device=device)
    compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=False)(
        x_src, wb, out_ref, scratch=sc, flags=fl
    )
    fn_tc = compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=True)
    _run_graph_check(
        x,
        x_src,
        dummy_f32,
        torch.ones_like(dummy_f32),
        lambda: fn_tc(x, wb, out_pdl, scratch=sc, flags=fl),
        out_pdl,
        out_ref,
    )


@torch.inference_mode()
def test_pdl_sass_acqbulk_ordering_and_no_ldg_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify via cuobjdump -sass that consumer-PDL kernels emit ACQBULK before all LDGs."""
    device = _require_sm120()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")
    ordinal = int(device.index or 0)

    cache_dir = tmp_path / "pdl_sass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    cached_fns = (
        compile_nvfp4_tc_gemv,
        compile_mxfp8_tc_gemv,
        compile_mxfp8_tc_gemv_rope,
        compile_grouped_woa_tc_gemv,
        compile_tc_projection,
        compile_dual_tc_projection,
    )
    clear_compile_cache()
    for fn in cached_fns:
        fn.cache_clear()
    try:
        compile_nvfp4_tc_gemv(
            ordinal, 2048, 5120, 5120, 8, 2, 4, n_per_cta=64, use_pdl=True
        )
        compile_nvfp4_tc_gemv(
            ordinal, 2048, 5120, 5120, 8, 2, 4, n_per_cta=16, use_pdl=True
        )
        compile_mxfp8_tc_gemv(ordinal, 2112, 5120, 5120, 8, 2, 4, use_pdl=True)
        compile_mxfp8_tc_gemv_rope(ordinal, 1024, 5120, 5120, 8, 2, 4, use_pdl=True)
        compile_grouped_woa_tc_gemv(
            ordinal, 2, 1024, 4096, 8, 2, 4, fuse_inv_rope=True, use_pdl=True
        )
        compile_tc_projection(ordinal, 8, 4, 384, 5120, "float32", use_pdl=True)
        compile_dual_tc_projection(ordinal, 8, 4, 512, 384, 5120, use_pdl=True)
    finally:
        clear_compile_cache()
        for fn in cached_fns:
            fn.cache_clear()

    objs = sorted(cache_dir.rglob("*.o"))
    assert len(objs) >= 7, f"expected >= 7 compiled PDL objects, found {len(objs)}"
    ldg_re = re.compile(r"\b(LDG|UTMALDG|LDGSTS)\b")
    audited_funcs = 0
    for obj in objs:
        cubins = _extract_em_cuda_cubins(obj)
        assert cubins, f"no embedded EM_CUDA cubin found in {obj}"
        for cubin in cubins:
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                sass = subprocess.check_output([cuobjdump, "-sass", tf.name], text=True)
            for block in re.split(r"(?=Function\s*:\s*)", sass):
                m_fn = re.search(r"Function\s*:\s*(\S+)", block)
                if not m_fn:
                    continue
                audited_funcs += 1
                fname = m_fn.group(1)
                acq_seen = False
                before_acq: list[str] = []
                ldg_const: list[str] = []
                for line in block.splitlines():
                    if "ACQBULK" in line:
                        acq_seen = True
                    if ldg_re.search(line):
                        if not acq_seen:
                            before_acq.append(line.strip())
                        if "CONSTANT" in line:
                            ldg_const.append(line.strip())
                assert acq_seen, f"{fname}: missing ACQBULK in SASS"
                assert not before_acq, (
                    f"{fname}: ptxas hoisted {len(before_acq)} LDG(s) above ACQBULK: "
                    f"{before_acq[:3]}"
                )
                assert not ldg_const, (
                    f"{fname}: non-coherent LDG.E.CONSTANT found in consumer-PDL SASS: "
                    f"{ldg_const[:3]}"
                )
    assert audited_funcs >= 7


@triton.jit
def _pdl_timer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        constraints="=l",
        args=[],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _delayed_f32_scalar(dst_ptr, val: tl.constexpr, DELAY_NS: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_timer()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_timer()
    tl.store(dst_ptr, val)


@triton.jit
def _delayed_copy_u8(src_ptr, dst_ptr, COUNT: tl.constexpr, DELAY_NS: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_timer()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_timer()
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = offsets < COUNT
    tl.store(
        dst_ptr + offsets, tl.load(src_ptr + offsets, mask=mask, other=0), mask=mask
    )


@triton.jit
def _delayed_copy_pair_u8(
    src_a,
    dst_a,
    COUNT_A: tl.constexpr,
    src_b,
    dst_b,
    COUNT_B: tl.constexpr,
    DELAY_NS: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_timer()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_timer()
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask_a = offsets < COUNT_A
    tl.store(
        dst_a + offsets, tl.load(src_a + offsets, mask=mask_a, other=0), mask=mask_a
    )
    mask_b = offsets < COUNT_B
    tl.store(
        dst_b + offsets, tl.load(src_b + offsets, mask=mask_b, other=0), mask=mask_b
    )


@triton.jit
def _dependent_copy_u8(src_ptr, dst_ptr, COUNT: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    offsets = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = offsets < COUNT
    tl.store(
        dst_ptr + offsets, tl.load(src_ptr + offsets, mask=mask, other=0), mask=mask
    )


def _programmatic_edges(graph: torch.cuda.CUDAGraph) -> int:
    status, _, _, _, count = cudart.cudaGraphGetEdges(graph.raw_cuda_graph())
    assert status == cudart.cudaError_t.cudaSuccess
    status, _, _, data, returned = cudart.cudaGraphGetEdges(
        graph.raw_cuda_graph(), count
    )
    assert status == cudart.cudaError_t.cudaSuccess and returned == count
    return sum(
        int(edge.from_port) == 1 and int(edge.type) == 1 for edge in data[:returned]
    )


def _verify_delayed_pdl_graph(
    device: torch.device,
    *,
    poison_fn,
    run_body,
    check_fn,
    min_edges: int = 1,
    trials: int = 10,
    label: str = "",
) -> None:
    run_body()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(graph):
            run_body()
        graph.instantiate()
        edges = _programmatic_edges(graph)
        assert edges >= min_edges, (
            f"{label}: expected >= {min_edges} programmatic CUDA graph edges, got {edges}"
        )
        corrupt = 0
        for _ in range(trials):
            poison_fn()
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)
            if not check_fn():
                corrupt += 1
        assert corrupt == 0, (
            f"{label}: observed {corrupt}/{trials} PDL race corruptions"
        )
    finally:
        graph.reset()


@torch.inference_mode()
@pytest.mark.parametrize("n_per_cta", [16, 32, 64])
def test_pdl_delayed_nvfp4_global_scale_zero_corruption(n_per_cta: int) -> None:
    """NVFP4MultiRowTCGemvKernel waits before reading global_scale (0/10 corruption)."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    m, n, k, sk = 8, 512, 5120, 1
    x = torch.ones((m, k), dtype=torch.bfloat16, device=device) * 0.25
    w = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device=device)
    sw = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device=device)
    gs = torch.tensor([2.0], dtype=torch.float32, device=device)
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_pdl = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    fn_ref = compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=False)
    fn_pdl = compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=True)
    fn_ref(x, w, sw, gs, out_ref, None, None, None)
    torch.cuda.synchronize(device)

    def poison():
        gs.fill_(1.0)
        out_pdl.fill_(0.0)

    def body():
        _delayed_f32_scalar[(1,)](gs, val=2.0, DELAY_NS=300_000, launch_pdl=True)
        fn_pdl(x, w, sw, gs, out_pdl, None, None, None)

    _verify_delayed_pdl_graph(
        device,
        poison_fn=poison,
        run_body=body,
        check_fn=lambda: torch.equal(
            out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
        ),
        min_edges=1,
        trials=10,
        label=f"nvfp4_global_scale(n_per_cta={n_per_cta})",
    )


@torch.inference_mode()
def test_pdl_delayed_rhs_weight_producer_zero_corruption() -> None:
    """All 6 consumer-PDL GEMV kernels wait before reading delayed RHS weights/scales (0/10)."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(777)
    delay_ns = 300_000

    # 1. MXFP8MultiRowTCGemvKernel (n_per_cta=16 and 32)
    for n_per_cta in (16, 32):
        m, n, k, sk = 8, 512, 2048, 1
        x = (torch.randn((m, k), generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        w_src, s_src = _make_mxfp8_weight(n, k, device, seed=100 + n_per_cta)
        w_buf, s_buf = torch.empty_like(w_src), torch.empty_like(s_src)
        out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_pdl = torch.empty_like(out_ref)
        compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=False)(
            x, w_src, s_src, out_ref, None, None, None
        )
        fn_pdl = compile_mxfp8_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=True
        )
        grid = (triton.cdiv(max(w_src.numel(), s_src.numel()), 1024),)
        _verify_delayed_pdl_graph(
            device,
            poison_fn=lambda: (w_buf.zero_(), s_buf.fill_(127), out_pdl.zero_()),
            run_body=lambda: (
                _delayed_copy_pair_u8[grid](
                    w_src.view(-1),
                    w_buf.view(-1),
                    w_src.numel(),
                    s_src.view(-1),
                    s_buf.view(-1),
                    s_src.numel(),
                    DELAY_NS=delay_ns,
                    launch_pdl=True,
                ),
                fn_pdl(x, w_buf, s_buf, out_pdl, None, None, None),
            ),
            check_fn=lambda: torch.equal(
                out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
            ),
            label=f"mxfp8_delayed_rhs(n_per_cta={n_per_cta})",
        )

    # 2. NVFP4MultiRowTCGemvKernel (n_per_cta=16, 32, 64)
    for n_per_cta in (16, 32, 64):
        m, n, k, sk = 8, 512, 2048, 1
        x = (torch.randn((m, k), generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        w_src, s_src, gs = _make_nvfp4_weight(n, k, device, seed=200 + n_per_cta)
        w_buf, s_buf = torch.empty_like(w_src), torch.empty_like(s_src)
        out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_pdl = torch.empty_like(out_ref)
        compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=False)(
            x, w_src, s_src, gs, out_ref, None, None, None
        )
        fn_pdl = compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=True
        )
        grid = (triton.cdiv(max(w_src.numel(), s_src.numel()), 1024),)
        _verify_delayed_pdl_graph(
            device,
            poison_fn=lambda: (w_buf.zero_(), s_buf.zero_(), out_pdl.zero_()),
            run_body=lambda: (
                _delayed_copy_pair_u8[grid](
                    w_src.view(-1),
                    w_buf.view(-1),
                    w_src.numel(),
                    s_src.view(-1),
                    s_buf.view(-1),
                    s_src.numel(),
                    DELAY_NS=delay_ns,
                    launch_pdl=True,
                ),
                fn_pdl(x, w_buf, s_buf, gs, out_pdl, None, None, None),
            ),
            check_fn=lambda: torch.equal(
                out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
            ),
            label=f"nvfp4_delayed_rhs(n_per_cta={n_per_cta})",
        )

    # 3. GroupedWoaTCGemvKernel
    m, groups, rank, width, sk = 8, 2, 256, 2048, 2
    src = (torch.randn((m, groups, width), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    wa_src, sa_src = _make_mxfp8_weight(groups * rank, width, device, seed=301)
    wa_buf, sa_buf = torch.empty_like(wa_src), torch.empty_like(sa_src)
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, sk) // 4,
        dtype=torch.uint32,
        device=device,
    )
    out_ref = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
    out_pdl = torch.empty_like(out_ref)
    compile_grouped_woa_tc_gemv(ordinal, groups, rank, width, m, sk, 4, use_pdl=False)(
        src, pos, cs, wa_src, sa_src, out_ref, sc, fl, None
    )
    fn_woa = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, m, sk, 4, use_pdl=True
    )
    grid = (triton.cdiv(max(wa_src.numel(), sa_src.numel()), 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (wa_buf.zero_(), sa_buf.fill_(127), out_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_pair_u8[grid](
                wa_src.view(-1),
                wa_buf.view(-1),
                wa_src.numel(),
                sa_src.view(-1),
                sa_buf.view(-1),
                sa_src.numel(),
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_woa(src, pos, cs, wa_buf, sa_buf, out_pdl, sc, fl, None),
        ),
        check_fn=lambda: torch.equal(
            out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
        ),
        label="grouped_woa_delayed_rhs",
    )

    # 4. TensorCoreGemvKernel (chunk_k=64 and chunk_k=32)
    for k, sk in ((2048, 2), (96, 1)):
        m, n = 8, 256
        x = (torch.randn((m, k), generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        w_src = (torch.randn((n, k), generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        w_buf = torch.empty_like(w_src)
        sc_tc = (
            torch.empty(
                tc_splitk_scratch_bytes(m, n, sk) // 4,
                dtype=torch.float32,
                device=device,
            )
            if sk > 1
            else None
        )
        fl_tc = (
            torch.zeros(
                tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
            )
            if sk > 1
            else None
        )
        out_ref = torch.empty((m, n), dtype=torch.float32, device=device)
        out_pdl = torch.empty_like(out_ref)
        compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=False)(
            x, w_src, out_ref, scratch=sc_tc, flags=fl_tc
        )
        fn_tc = compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=True)
        w_nbytes = w_src.numel() * w_src.element_size()
        grid = (triton.cdiv(w_nbytes, 1024),)
        _verify_delayed_pdl_graph(
            device,
            poison_fn=lambda: (w_buf.zero_(), out_pdl.zero_()),
            run_body=lambda: (
                _delayed_copy_u8[grid](
                    w_src.view(torch.uint8).view(-1),
                    w_buf.view(torch.uint8).view(-1),
                    w_nbytes,
                    DELAY_NS=delay_ns,
                    launch_pdl=True,
                ),
                fn_tc(x, w_buf, out_pdl, scratch=sc_tc, flags=fl_tc),
            ),
            check_fn=lambda: torch.equal(
                out_pdl.view(torch.uint32), out_ref.view(torch.uint32)
            ),
            label=f"tc_gemv_delayed_rhs(k={k})",
        )

    # 5. DualBf16TCGemvKernel
    m, n_a, n_b, k, sk = 8, 256, 128, 2048, 2
    x = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    wa_src = (torch.randn((n_a, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    wb_src = (torch.randn((n_b, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    wa_buf, wb_buf = torch.empty_like(wa_src), torch.empty_like(wb_src)
    sc_d = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, sk), dtype=torch.float32, device=device
    )
    fl_d = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    oa_ref = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob_ref = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oa_pdl, ob_pdl = torch.empty_like(oa_ref), torch.empty_like(ob_ref)
    compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=False)(
        x, wa_src, wb_src, oa_ref, ob_ref, scratch=sc_d, flags=fl_d
    )
    fn_dual = compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=True)
    wa_bytes = wa_src.numel() * wa_src.element_size()
    wb_bytes = wb_src.numel() * wb_src.element_size()
    grid = (triton.cdiv(max(wa_bytes, wb_bytes), 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (
            wa_buf.zero_(),
            wb_buf.zero_(),
            oa_pdl.zero_(),
            ob_pdl.zero_(),
        ),
        run_body=lambda: (
            _delayed_copy_pair_u8[grid](
                wa_src.view(torch.uint8).view(-1),
                wa_buf.view(torch.uint8).view(-1),
                wa_bytes,
                wb_src.view(torch.uint8).view(-1),
                wb_buf.view(torch.uint8).view(-1),
                wb_bytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_dual(x, wa_buf, wb_buf, oa_pdl, ob_pdl, scratch=sc_d, flags=fl_d),
        ),
        check_fn=lambda: (
            torch.equal(oa_pdl.view(torch.uint16), oa_ref.view(torch.uint16))
            and torch.equal(ob_pdl.view(torch.uint32), ob_ref.view(torch.uint32))
        ),
        label="dual_tc_delayed_rhs",
    )

    # 6. Bf16GemmKernel (backend="mma")
    m, n, k = 16, 256, 1024
    x = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    w_src = (torch.randn((n, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    w_buf = torch.empty_like(w_src)
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_pdl = torch.empty_like(out_ref)
    compile_projection(
        ordinal,
        "mma",
        8,
        n,
        k,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        None,
        128,
        use_pdl=False,
    )(x, w_src, out_ref)
    fn_mma = compile_projection(
        ordinal,
        "mma",
        8,
        n,
        k,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        None,
        128,
        use_pdl=True,
    )
    w_nbytes = w_src.numel() * w_src.element_size()
    grid = (triton.cdiv(w_nbytes, 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (w_buf.zero_(), out_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[grid](
                w_src.view(torch.uint8).view(-1),
                w_buf.view(torch.uint8).view(-1),
                w_nbytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_mma(x, w_buf, out_pdl),
        ),
        check_fn=lambda: torch.equal(
            out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
        ),
        label="bf16_mma_delayed_rhs",
    )


@torch.inference_mode()
def test_pdl_delayed_activation_producer_all_decode_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All consumer-PDL decode GEMVs, W4A8CompactMicro, and MLA decode+merge pass 0/10."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(900)
    delay_ns = 300_000

    # 1. MXFP8MultiRowTCGemvKernel (fused RoPE)
    m, n, k, sk = 8, 512, 2048, 2
    x_src = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    x_buf = torch.empty_like(x_src)
    w, s = _make_mxfp8_weight(n, k, device, seed=501)
    cos_sin = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_pdl = torch.empty_like(out_ref)
    x_nbytes = x_src.numel() * x_src.element_size()
    grid = (triton.cdiv(x_nbytes, 1024),)
    compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=False)(
        x_src, w, s, out_ref, cos_sin, sc, fl, None
    )
    fn_mx = compile_mxfp8_tc_gemv_rope(ordinal, n, k, k, m, sk, 4, use_pdl=True)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (x_buf.zero_(), out_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[grid](
                x_src.view(torch.uint8).view(-1),
                x_buf.view(torch.uint8).view(-1),
                x_nbytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_mx(x_buf, w, s, out_pdl, cos_sin, sc, fl, None),
        ),
        check_fn=lambda: torch.equal(
            out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
        ),
        label="mxfp8_rope_delayed_act",
    )

    # 2. NVFP4MultiRowTCGemvKernel (n_per_cta=16 and 64)
    for n_per_cta in (16, 64):
        w4, s4, gs4 = _make_nvfp4_weight(n, k, device, seed=510 + n_per_cta)
        sc4 = torch.empty(
            nvfp4_tc_gemv_workspace_bytes(m, n, sk, n_per_cta) // 4,
            dtype=torch.float32,
            device=device,
        )
        fl4 = torch.zeros(
            nvfp4_tc_gemv_flags_bytes(n, sk, n_per_cta) // 4,
            dtype=torch.uint32,
            device=device,
        )
        compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=False)(
            x_src, w4, s4, gs4, out_ref, sc4, fl4, None
        )
        fn_fp4 = compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, sk, 4, n_per_cta, use_pdl=True
        )
        _verify_delayed_pdl_graph(
            device,
            poison_fn=lambda: (x_buf.zero_(), out_pdl.zero_()),
            run_body=lambda: (
                _delayed_copy_u8[grid](
                    x_src.view(torch.uint8).view(-1),
                    x_buf.view(torch.uint8).view(-1),
                    x_nbytes,
                    DELAY_NS=delay_ns,
                    launch_pdl=True,
                ),
                fn_fp4(x_buf, w4, s4, gs4, out_pdl, sc4, fl4, None),
            ),
            check_fn=lambda: torch.equal(
                out_pdl.view(torch.uint16), out_ref.view(torch.uint16)
            ),
            label=f"nvfp4_delayed_act(n_per_cta={n_per_cta})",
        )

    # 3. GroupedWoaTCGemvKernel (delayed act -> GroupedWoa -> dependent PDL consumer)
    groups, rank, width, woa_sk = 2, 256, 2048, 2
    woa_src = (torch.randn((m, groups, width), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    woa_buf = torch.empty_like(woa_src)
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=520)
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc_w = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, woa_sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl_w = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, woa_sk) // 4,
        dtype=torch.uint32,
        device=device,
    )
    woa_ref = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
    woa_pdl = torch.empty_like(woa_ref)
    woa_probe = torch.empty_like(woa_ref)
    compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, m, woa_sk, 4, fuse_inv_rope=True, use_pdl=False
    )(woa_src, pos, cs, wa, sa, woa_ref, sc_w, fl_w, None)
    fn_woa = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, m, woa_sk, 4, fuse_inv_rope=True, use_pdl=True
    )
    woa_in_bytes = woa_src.numel() * woa_src.element_size()
    woa_out_bytes = woa_pdl.numel() * woa_pdl.element_size()
    woa_in_grid = (triton.cdiv(woa_in_bytes, 1024),)
    woa_out_grid = (triton.cdiv(woa_out_bytes, 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (woa_buf.zero_(), woa_pdl.zero_(), woa_probe.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[woa_in_grid](
                woa_src.view(torch.uint8).view(-1),
                woa_buf.view(torch.uint8).view(-1),
                woa_in_bytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_woa(woa_buf, pos, cs, wa, sa, woa_pdl, sc_w, fl_w, None),
            _dependent_copy_u8[woa_out_grid](
                woa_pdl.view(torch.uint8).view(-1),
                woa_probe.view(torch.uint8).view(-1),
                woa_out_bytes,
                launch_pdl=True,
            ),
        ),
        check_fn=lambda: (
            torch.equal(woa_pdl.view(torch.uint16), woa_ref.view(torch.uint16))
            and torch.equal(woa_probe.view(torch.uint16), woa_ref.view(torch.uint16))
        ),
        min_edges=2,
        label="grouped_woa_delayed_act",
    )

    # 4. TensorCoreGemvKernel + DualBf16TCGemvKernel + Bf16GemmKernel + SmallNGemvKernel
    wb = (torch.randn((n, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    sc_tc = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl_tc = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    tc_ref = torch.empty((m, n), dtype=torch.float32, device=device)
    tc_pdl = torch.empty_like(tc_ref)
    compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=False)(
        x_src, wb, tc_ref, scratch=sc_tc, flags=fl_tc
    )
    fn_tc = compile_tc_projection(ordinal, m, sk, n, k, "float32", use_pdl=True)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (x_buf.zero_(), tc_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[grid](
                x_src.view(torch.uint8).view(-1),
                x_buf.view(torch.uint8).view(-1),
                x_nbytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_tc(x_buf, wb, tc_pdl, scratch=sc_tc, flags=fl_tc),
        ),
        check_fn=lambda: torch.equal(
            tc_pdl.view(torch.uint32), tc_ref.view(torch.uint32)
        ),
        label="tc_gemv_delayed_act",
    )

    n_a, n_b = 256, 128
    w_a = (torch.randn((n_a, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    w_b = (torch.randn((n_b, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    sc_d = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, sk), dtype=torch.float32, device=device
    )
    fl_d = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    oa_ref = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob_ref = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oa_pdl, ob_pdl = torch.empty_like(oa_ref), torch.empty_like(ob_ref)
    compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=False)(
        x_src, w_a, w_b, oa_ref, ob_ref, scratch=sc_d, flags=fl_d
    )
    fn_dual = compile_dual_tc_projection(ordinal, m, sk, n_a, n_b, k, use_pdl=True)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (x_buf.zero_(), oa_pdl.zero_(), ob_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[grid](
                x_src.view(torch.uint8).view(-1),
                x_buf.view(torch.uint8).view(-1),
                x_nbytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            fn_dual(x_buf, w_a, w_b, oa_pdl, ob_pdl, scratch=sc_d, flags=fl_d),
        ),
        check_fn=lambda: (
            torch.equal(oa_pdl.view(torch.uint16), oa_ref.view(torch.uint16))
            and torch.equal(ob_pdl.view(torch.uint32), ob_ref.view(torch.uint32))
        ),
        label="dual_tc_delayed_act",
    )

    for backend in ("mma", "simt"):
        out_b_ref = torch.empty((m, n_b), dtype=torch.bfloat16, device=device)
        out_b_pdl = torch.empty_like(out_b_ref)
        compile_projection(
            ordinal,
            backend,
            8,
            n_b,
            k,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            None,
            128,
            use_pdl=False,
        )(x_src, w_b, out_b_ref)
        fn_b = compile_projection(
            ordinal,
            backend,
            8,
            n_b,
            k,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            None,
            128,
            use_pdl=True,
        )
        _verify_delayed_pdl_graph(
            device,
            poison_fn=lambda: (x_buf.zero_(), out_b_pdl.zero_()),
            run_body=lambda: (
                _delayed_copy_u8[grid](
                    x_src.view(torch.uint8).view(-1),
                    x_buf.view(torch.uint8).view(-1),
                    x_nbytes,
                    DELAY_NS=delay_ns,
                    launch_pdl=True,
                ),
                fn_b(x_buf, w_b, out_b_pdl),
            ),
            check_fn=lambda: torch.equal(
                out_b_pdl.view(torch.uint16), out_b_ref.view(torch.uint16)
            ),
            label=f"bf16_{backend}_delayed_act",
        )

    # 5. W4A8CompactMicro (coalesced=True, use_pdl=True): delayed act -> 4-stage PDL MoE
    from tests.experimental.b12x.moe.test_w4a8_compact_coalesced import (
        _make_experts,
    )

    m_moe, k_moe, n_moe, top_k, num_experts = 8, 5120, 576, 6, 32
    experts, *_ = _make_experts(
        device,
        num_experts=num_experts,
        hidden_size=k_moe,
        intermediate_size=n_moe,
        csf=False,
        seed=71,
    )
    impl = experts._impl
    rep = impl.representation.value
    a_src = (torch.randn((m_moe, k_moe), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    a_buf = torch.empty_like(a_src)
    ids = torch.randint(
        0, num_experts, (m_moe, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    ids[-1, :] = -1
    weights = torch.softmax(torch.randn((m_moe, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    scratch = torch.empty(
        micro_scratch_nbytes(m_moe, k_moe, n_moe, top_k),
        dtype=torch.uint8,
        device=device,
    )
    moe_ref = torch.empty((m_moe, k_moe), dtype=torch.bfloat16, device=device)
    moe_pdl = torch.empty_like(moe_ref)
    common = dict(
        scratch=scratch,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=rep.w13_sfb,
        w2=rep.w2_rp,
        w2_scales=rep.w2_sfb,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=m_moe,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        coalesced=True,
    )
    launch_w4a8_compact_micro(**common, a=a_src, output=moe_ref, use_pdl=False)
    torch.cuda.synchronize(device)
    a_nbytes = a_src.numel() * a_src.element_size()
    a_grid = (triton.cdiv(a_nbytes, 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (a_buf.zero_(), moe_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[a_grid](
                a_src.view(torch.uint8).view(-1),
                a_buf.view(torch.uint8).view(-1),
                a_nbytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            launch_w4a8_compact_micro(**common, a=a_buf, output=moe_pdl, use_pdl=True),
        ),
        check_fn=lambda: torch.equal(
            moe_pdl.view(torch.uint16), moe_ref.view(torch.uint16)
        ),
        min_edges=4,
        label="w4a8_compact_micro_delayed_act",
    )

    # 6. UnifiedDecodeKernel + SparseMLASplitDecodeMergeKernel delayed Q producer
    #    (exercises both empty and non-empty split launch_dependents paths)
    rows, heads = 4, 16
    q_src, mc, mi, ec, ei = _make_dsv4_mla_case(
        rows=rows, heads=heads, main_width=128, extra_width=256, device=device, seed=83
    )
    q_buf = torch.empty_like(q_src)
    ml = torch.tensor([128, 96, 64, 0], dtype=torch.int32, device=device)
    el = torch.tensor([256, 128, 64, 0], dtype=torch.int32, device=device)
    ws = _make_mla_workspace(
        rows=rows, heads=heads, width=384, max_chunks=8, device=device
    )
    mla_ref = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    mla_pdl = torch.empty_like(mla_ref)
    mla_kwargs = dict(
        swa_k_cache=mc,
        swa_indices=mi,
        swa_topk_lengths=ml,
        indexed_k_cache=ec,
        indexed_indices=ei,
        indexed_topk_lengths=el,
        indexed_page_size=64,
        workspace=ws,
        sm_scale=512**-0.5,
        swa_page_size=64,
        forced_num_splits=4,
    )
    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "0")
    monkeypatch.setenv("B12X_MLA_MERGE_PDL", "0")
    mla_kernel.run_unified_decode(q_all=q_src, out=mla_ref, **mla_kwargs)
    torch.cuda.synchronize(device)
    monkeypatch.setenv("B12X_MLA_DECODE_PDL", "1")
    monkeypatch.setenv("B12X_MLA_MERGE_PDL", "1")
    q_nbytes = q_src.numel() * q_src.element_size()
    q_grid = (triton.cdiv(q_nbytes, 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (q_buf.zero_(), mla_pdl.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[q_grid](
                q_src.view(torch.uint8).view(-1),
                q_buf.view(torch.uint8).view(-1),
                q_nbytes,
                DELAY_NS=delay_ns,
                launch_pdl=True,
            ),
            mla_kernel.run_unified_decode(q_all=q_buf, out=mla_pdl, **mla_kwargs),
        ),
        check_fn=lambda: torch.equal(
            mla_pdl.view(torch.uint16), mla_ref.view(torch.uint16)
        ),
        min_edges=2,
        label="mla_decode_and_merge_delayed_q",
    )


@torch.inference_mode()
def test_pdl_chained_producer_edges_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify new producer launch_dependents edges (paged_kv_write, MLA merge + sink merge -> wo,
    dual_tc -> tc, simt bf16 -> tc, mma bf16 -> tc) preserve 0-ULP bit-exact parity on every
    poisoned CUDA-graph replay."""
    from b12x.attention import paged_kv_write
    from b12x.preparation import PreparedCall, PreparationSession

    device = _require_sm120()
    ordinal = torch.cuda.current_device()
    gen = torch.Generator(device="cpu").manual_seed(202612)

    def _capture_and_replay(
        run_fn, poison_fn, *, check_fn=None, repeats: int = 4
    ) -> None:
        # Warmup eager before capture.
        run_fn()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_fn()
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            poison_fn()
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)
            if check_fn is not None:
                check_fn()

    def _assert_untouched_slots_byte_exact(
        tensor: torch.Tensor,
        expected: torch.Tensor,
        untouched_page0_slots: tuple[int, ...],
    ) -> None:
        t_bytes = tensor.view(torch.uint8)
        e_bytes = expected.view(torch.uint8)
        for slot_idx in untouched_page0_slots:
            assert torch.equal(t_bytes[0, slot_idx], e_bytes[0, slot_idx])
        assert torch.equal(t_bytes[1:], e_bytes[1:])

    # 1. PagedKVWriteKernel producer (BF16 data-dependent chain into PDL TC-GEMV, plus FP8/NVFP4
    #    padded-slot preservation under open PreparationSession and CUDA-graph replay).
    num_tokens, num_pages, page_size, num_kv_heads, head_dim = 8, 2, 8, 4, 128
    untouched_p0 = (4, 7)
    key_a = (
        torch.randn((num_tokens, num_kv_heads, head_dim), generator=gen) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    val_a = (
        torch.randn((num_tokens, num_kv_heads, head_dim), generator=gen) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    key_b = (
        torch.randn((num_tokens, num_kv_heads, head_dim), generator=gen) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    val_b = (
        torch.randn((num_tokens, num_kv_heads, head_dim), generator=gen) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    key_live = key_a.clone()
    val_live = val_a.clone()
    slots = torch.tensor([0, 1, 2, 3, -1, 5, 6, -1], dtype=torch.int64, device=device)

    # 1a. BF16 paged_kv_write -> data-dependent TC-GEMV consuming the written k_cache rows.
    k_flat_dim = num_kv_heads * head_dim
    n_gemv, sk_kv = 256, 2
    w_kv = (torch.randn((n_gemv, k_flat_dim), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    kv_tc_sc = torch.empty(
        tc_splitk_scratch_bytes(page_size, n_gemv, sk_kv) // 4,
        dtype=torch.float32,
        device=device,
    )
    kv_tc_fl = torch.zeros(
        tc_splitk_flags_bytes(n_gemv, sk_kv) // 4,
        dtype=torch.uint32,
        device=device,
    )
    tc_kv_off = compile_tc_projection(
        ordinal, page_size, sk_kv, n_gemv, k_flat_dim, "bfloat16", use_pdl=False
    )
    tc_kv_on = compile_tc_projection(
        ordinal, page_size, sk_kv, n_gemv, k_flat_dim, "bfloat16", use_pdl=True
    )

    k_sentinel_bf16 = torch.full(
        (num_pages, page_size, num_kv_heads, head_dim),
        1.25,
        dtype=torch.bfloat16,
        device=device,
    )
    v_sentinel_bf16 = torch.full_like(k_sentinel_bf16, -0.75)
    k_cache_bf16 = k_sentinel_bf16.clone()
    v_cache_bf16 = v_sentinel_bf16.clone()
    kv_out_off = torch.empty((page_size, n_gemv), dtype=torch.bfloat16, device=device)
    kv_out_on = torch.empty_like(kv_out_off)
    bf16_decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=device,
            kv_dtype="bfloat16",
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            page_size=page_size,
        )
    )
    bf16_args = dict(
        key=key_live,
        value=val_live,
        k_cache=k_cache_bf16,
        v_cache=v_cache_bf16,
        slot_mapping=slots,
    )
    with PreparationSession(device=device, autotune=False) as sess:
        bf16_plan = sess.prepare(
            (
                bf16_decl.request(
                    name="kv_bf16",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(**bf16_args)
                    ),
                ),
            )
        ).plans["kv_bf16"]

        def _kv_chain_off():
            paged_kv_write.run(bf16_plan, **bf16_args)
            tc_kv_off(
                k_cache_bf16[0].view(page_size, k_flat_dim),
                w_kv,
                kv_out_off,
                scratch=kv_tc_sc,
                flags=kv_tc_fl,
            )

        def _kv_chain_on():
            paged_kv_write.run(bf16_plan, **bf16_args)
            tc_kv_on(
                k_cache_bf16[0].view(page_size, k_flat_dim),
                w_kv,
                kv_out_on,
                scratch=kv_tc_sc,
                flags=kv_tc_fl,
            )

        def _poison_bf16_kv(out_buf: torch.Tensor) -> None:
            k_cache_bf16.copy_(k_sentinel_bf16)
            v_cache_bf16.copy_(v_sentinel_bf16)
            out_buf.zero_()

        # Mutate live inputs to key_b/val_b after capture, restore sentinel before every replay.
        key_live.copy_(key_b)
        val_live.copy_(val_b)
        _capture_and_replay(
            _kv_chain_off,
            lambda: _poison_bf16_kv(kv_out_off),
            repeats=1,
        )
        ref_k_cache = k_cache_bf16.clone()
        ref_v_cache = v_cache_bf16.clone()
        ref_kv_out = kv_out_off.clone()

        def _check_bf16_kv_replay() -> None:
            assert torch.equal(
                k_cache_bf16.view(torch.uint16), ref_k_cache.view(torch.uint16)
            )
            assert torch.equal(
                v_cache_bf16.view(torch.uint16), ref_v_cache.view(torch.uint16)
            )
            assert torch.equal(
                kv_out_on.view(torch.uint16), ref_kv_out.view(torch.uint16)
            )
            for written_slot in (0, 1, 2, 3, 5, 6):
                assert torch.equal(
                    k_cache_bf16[0, written_slot].view(torch.uint16),
                    key_b[written_slot].view(torch.uint16),
                )
                assert torch.equal(
                    v_cache_bf16[0, written_slot].view(torch.uint16),
                    val_b[written_slot].view(torch.uint16),
                )
            _assert_untouched_slots_byte_exact(
                k_cache_bf16, k_sentinel_bf16, untouched_p0
            )
            _assert_untouched_slots_byte_exact(
                v_cache_bf16, v_sentinel_bf16, untouched_p0
            )

        _capture_and_replay(
            _kv_chain_on,
            lambda: _poison_bf16_kv(kv_out_on),
            check_fn=_check_bf16_kv_replay,
        )

    # 1b. FP8 and NVFP4 paged_kv_write CUDA-graph replay parity + byte-exact untouched slots.
    for kv_dtype in ("float8_e4m3fn", "nvfp4_4o6k"):
        decl = paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                kv_dtype=kv_dtype,
                num_kv_heads=num_kv_heads,
                head_dim_k=head_dim,
                head_dim_v=head_dim,
                page_size=page_size,
            )
        )
        if kv_dtype == "nvfp4_4o6k":
            k_sentinel = torch.full(
                (num_pages, page_size, num_kv_heads, head_dim // 2),
                0xA5,
                dtype=torch.uint8,
                device=device,
            )
            v_sentinel = torch.full_like(k_sentinel, 0x5A)
            ks_sentinel = torch.full(
                (num_pages, page_size, num_kv_heads, head_dim // 16),
                0x3C,
                dtype=torch.uint8,
                device=device,
            )
            vs_sentinel = torch.full_like(ks_sentinel, 0xC3)
            k_c = k_sentinel.clone()
            v_c = v_sentinel.clone()
            k_s = ks_sentinel.clone()
            v_s = vs_sentinel.clone()
            args = dict(
                key=key_live,
                value=val_live,
                k_cache=k_c,
                v_cache=v_c,
                slot_mapping=slots,
                k_scales=k_s,
                v_scales=v_s,
            )
        else:
            k_sentinel = torch.full(
                (num_pages, page_size, num_kv_heads, head_dim),
                0xA5,
                dtype=torch.uint8,
                device=device,
            )
            v_sentinel = torch.full_like(k_sentinel, 0x5A)
            ks_sentinel = None
            vs_sentinel = None
            k_c = k_sentinel.clone()
            v_c = v_sentinel.clone()
            k_s = None
            v_s = None
            args = dict(
                key=key_live,
                value=val_live,
                k_cache=k_c,
                v_cache=v_c,
                slot_mapping=slots,
                k_scale=torch.ones((1,), dtype=torch.float32, device=device),
                v_scale=torch.ones((1,), dtype=torch.float32, device=device),
            )
        with PreparationSession(device=device, autotune=False) as sess:
            plan = sess.prepare(
                (
                    decl.request(
                        name=f"kv_{kv_dtype}",
                        prepare_call=lambda st, _args=args: PreparedCall(
                            run=lambda: st.run(**_args)
                        ),
                    ),
                )
            ).plans[f"kv_{kv_dtype}"]

            def _poison_quant_kv() -> None:
                k_c.copy_(k_sentinel)
                v_c.copy_(v_sentinel)
                if k_s is not None:
                    k_s.copy_(ks_sentinel)
                    v_s.copy_(vs_sentinel)

            # Eager reference vs CUDA-graph replay must be bit-exact and preserve every
            # untouched K/V (and NVFP4 scale) slot byte-for-byte.
            _poison_quant_kv()
            paged_kv_write.run(plan, **args)
            torch.cuda.synchronize(device)
            k_ref = k_c.clone()
            v_ref = v_c.clone()
            ks_ref = k_s.clone() if k_s is not None else None
            vs_ref = v_s.clone() if v_s is not None else None

            def _check_quant_kv_replay() -> None:
                assert torch.equal(k_c, k_ref)
                assert torch.equal(v_c, v_ref)
                assert not torch.equal(k_c[0, 0], k_sentinel[0, 0])
                assert not torch.equal(v_c[0, 0], v_sentinel[0, 0])
                _assert_untouched_slots_byte_exact(k_c, k_sentinel, untouched_p0)
                _assert_untouched_slots_byte_exact(v_c, v_sentinel, untouched_p0)
                if ks_ref is not None:
                    assert torch.equal(k_s, ks_ref)
                    assert torch.equal(v_s, vs_ref)
                    _assert_untouched_slots_byte_exact(k_s, ks_sentinel, untouched_p0)
                    _assert_untouched_slots_byte_exact(v_s, vs_sentinel, untouched_p0)

            _capture_and_replay(
                lambda: paged_kv_write.run(plan, **args),
                _poison_quant_kv,
                check_fn=_check_quant_kv_replay,
            )

    # 2. 3-stage MLA decode -> MLA merge (regular + sink merge!) -> GroupedWoaTCGemvKernel
    #    under captured CUDA-graph replay with zero-poisoned intermediates verified every replay.
    rows, heads = 4, 8
    q_src, mc, mi, ec, ei = _make_dsv4_mla_case(
        rows=rows, heads=heads, main_width=128, extra_width=256, device=device, seed=101
    )
    ml = torch.tensor([128, 96, 64, 32], dtype=torch.int32, device=device)
    el = torch.tensor([256, 128, 64, 32], dtype=torch.int32, device=device)
    ws = _make_mla_workspace(
        rows=rows, heads=heads, width=384, max_chunks=8, device=device
    )
    mla_mid = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
    groups, rank, width, sk = 2, 1024, 2048, 2
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=109)
    pos = torch.arange(rows, dtype=torch.int64, device=device)
    cs_cache = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    wo_sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(rows, groups, rank, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    wo_fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, sk) // 4,
        dtype=torch.uint32,
        device=device,
    )
    wo_out_off = torch.empty((rows, groups * rank), dtype=torch.bfloat16, device=device)
    wo_out_on = torch.empty_like(wo_out_off)
    attn_sink = (
        torch.randn((heads,), generator=gen, dtype=torch.float32).to(device) * 0.1
    )
    wo_off_fn = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, rows, sk, 4, use_pdl=False
    )
    wo_on_fn = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, rows, sk, 4, use_pdl=True
    )
    monkeypatch.delenv("B12X_MLA_DECODE_PDL", raising=False)
    monkeypatch.delenv("B12X_MLA_MERGE_PDL", raising=False)

    for sink_arg in (None, attn_sink):
        mla_kwargs = dict(
            q_all=q_src,
            swa_k_cache=mc,
            swa_indices=mi,
            swa_topk_lengths=ml,
            indexed_k_cache=ec,
            indexed_indices=ei,
            indexed_topk_lengths=el,
            indexed_page_size=64,
            workspace=ws,
            sm_scale=512**-0.5,
            swa_page_size=64,
            forced_num_splits=4,
            attn_sink=sink_arg,
        )
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        _capture_and_replay(
            lambda: (
                mla_kernel.run_unified_decode(out=mla_mid, **mla_kwargs),
                wo_off_fn(
                    mla_mid.view(rows, groups, width),
                    pos,
                    cs_cache,
                    wa,
                    sa,
                    wo_out_off,
                    wo_sc,
                    wo_fl,
                    None,
                ),
            ),
            lambda: (mla_mid.zero_(), wo_out_off.zero_()),
            repeats=1,
        )
        ref_mla = mla_mid.clone()
        ref_wo = wo_out_off.clone()

        def _check_mla_replay(_ref_mla=ref_mla, _ref_wo=ref_wo) -> None:
            assert torch.equal(mla_mid.view(torch.uint16), _ref_mla.view(torch.uint16))
            assert torch.equal(wo_out_on.view(torch.uint16), _ref_wo.view(torch.uint16))

        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        _capture_and_replay(
            lambda: (
                mla_kernel.run_unified_decode(out=mla_mid, **mla_kwargs),
                wo_on_fn(
                    mla_mid.view(rows, groups, width),
                    pos,
                    cs_cache,
                    wa,
                    sa,
                    wo_out_on,
                    wo_sc,
                    wo_fl,
                    None,
                ),
            ),
            lambda: (mla_mid.zero_(), wo_out_on.zero_()),
            check_fn=_check_mla_replay,
        )

    # 3. DualBf16TCGemvKernel (producer) -> TensorCoreGemvKernel under CUDA-graph replay.
    m, k, n_a, n_b, n_out, sk_d = 4, 2048, 2048, 256, 512, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wa_bf16 = (torch.randn((n_a, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wb_bf16 = (torch.randn((n_b, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wc_bf16 = (torch.randn((n_out, n_a), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    d_sc = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, sk_d), dtype=torch.float32, device=device
    )
    d_fl = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    t_sc = torch.empty(
        tc_splitk_scratch_bytes(m, n_out, sk_d) // 4, dtype=torch.float32, device=device
    )
    t_fl = torch.zeros(
        tc_splitk_flags_bytes(n_out, sk_d) // 4, dtype=torch.uint32, device=device
    )
    oa = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oc_off = torch.empty((m, n_out), dtype=torch.bfloat16, device=device)
    oc_on = torch.empty_like(oc_off)

    dual_off = compile_dual_tc_projection(ordinal, m, sk_d, n_a, n_b, k, use_pdl=False)
    dual_on = compile_dual_tc_projection(ordinal, m, sk_d, n_a, n_b, k, use_pdl=True)
    tc_off = compile_tc_projection(
        ordinal, m, sk_d, n_out, n_a, "bfloat16", use_pdl=False
    )
    tc_on = compile_tc_projection(
        ordinal, m, sk_d, n_out, n_a, "bfloat16", use_pdl=True
    )

    _capture_and_replay(
        lambda: (
            dual_off(x, wa_bf16, wb_bf16, oa, ob, scratch=d_sc, flags=d_fl),
            tc_off(oa, wc_bf16, oc_off, scratch=t_sc, flags=t_fl),
        ),
        lambda: (oa.zero_(), ob.zero_(), oc_off.zero_()),
        repeats=1,
    )
    ref_oa, ref_ob, ref_oc = oa.clone(), ob.clone(), oc_off.clone()

    def _check_dual_replay() -> None:
        assert torch.equal(oa.view(torch.uint16), ref_oa.view(torch.uint16))
        assert torch.equal(ob.view(torch.uint32), ref_ob.view(torch.uint32))
        assert torch.equal(oc_on.view(torch.uint16), ref_oc.view(torch.uint16))

    _capture_and_replay(
        lambda: (
            dual_on(x, wa_bf16, wb_bf16, oa, ob, scratch=d_sc, flags=d_fl),
            tc_on(oa, wc_bf16, oc_on, scratch=t_sc, flags=t_fl),
        ),
        lambda: (oa.zero_(), ob.zero_(), oc_on.zero_()),
        check_fn=_check_dual_replay,
    )

    # 4. SmallNGemvKernel ("simt" producer) -> TensorCoreGemvKernel under CUDA-graph replay.
    n_small = 64
    w_sm = (torch.randn((n_small, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_sm2 = (torch.randn((n_out, n_small), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    mid_sm = torch.empty((m, n_small), dtype=torch.bfloat16, device=device)
    out_sm_off = torch.empty((m, n_out), dtype=torch.bfloat16, device=device)
    out_sm_on = torch.empty_like(out_sm_off)
    simt_off = compile_projection(
        ordinal,
        "simt",
        4,
        n_small,
        k,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        None,
        128,
        use_pdl=False,
    )
    simt_on = compile_projection(
        ordinal,
        "simt",
        4,
        n_small,
        k,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        None,
        128,
        use_pdl=True,
    )
    tc_sm_off = compile_tc_projection(
        ordinal, m, 1, n_out, n_small, "bfloat16", use_pdl=False
    )
    tc_sm_on = compile_tc_projection(
        ordinal, m, 1, n_out, n_small, "bfloat16", use_pdl=True
    )
    _capture_and_replay(
        lambda: (simt_off(x, w_sm, mid_sm), tc_sm_off(mid_sm, w_sm2, out_sm_off)),
        lambda: (mid_sm.zero_(), out_sm_off.zero_()),
        repeats=1,
    )
    ref_mid_sm = mid_sm.clone()
    ref_sm = out_sm_off.clone()

    def _check_simt_replay() -> None:
        assert torch.equal(mid_sm.view(torch.uint16), ref_mid_sm.view(torch.uint16))
        assert torch.equal(out_sm_on.view(torch.uint16), ref_sm.view(torch.uint16))

    _capture_and_replay(
        lambda: (simt_on(x, w_sm, mid_sm), tc_sm_on(mid_sm, w_sm2, out_sm_on)),
        lambda: (mid_sm.zero_(), out_sm_on.zero_()),
        check_fn=_check_simt_replay,
    )

    # 5. Bf16GemmKernel ("mma" producer) -> TensorCoreGemvKernel under CUDA-graph replay.
    m_mma, k_mma, n_mma, n_mma_out = 16, 512, 256, 256
    x_mma = (torch.randn((m_mma, k_mma), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_mma = (torch.randn((n_mma, k_mma), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_mma2 = (torch.randn((n_mma_out, n_mma), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    mid_mma = torch.empty((m_mma, n_mma), dtype=torch.bfloat16, device=device)
    out_mma_off = torch.empty((m_mma, n_mma_out), dtype=torch.bfloat16, device=device)
    out_mma_on = torch.empty_like(out_mma_off)
    mma_off = compile_projection(
        ordinal,
        "mma",
        8,
        n_mma,
        k_mma,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        None,
        128,
        use_pdl=False,
    )
    mma_on = compile_projection(
        ordinal,
        "mma",
        8,
        n_mma,
        k_mma,
        "bfloat16",
        "bfloat16",
        "bfloat16",
        None,
        128,
        use_pdl=True,
    )
    tc_mma_off = compile_tc_projection(
        ordinal, m_mma, 1, n_mma_out, n_mma, "bfloat16", use_pdl=False
    )
    tc_mma_on = compile_tc_projection(
        ordinal, m_mma, 1, n_mma_out, n_mma, "bfloat16", use_pdl=True
    )
    _capture_and_replay(
        lambda: (
            mma_off(x_mma, w_mma, mid_mma),
            tc_mma_off(mid_mma, w_mma2, out_mma_off),
        ),
        lambda: (mid_mma.zero_(), out_mma_off.zero_()),
        repeats=1,
    )
    ref_mid_mma = mid_mma.clone()
    ref_mma = out_mma_off.clone()

    def _check_mma_replay() -> None:
        assert torch.equal(mid_mma.view(torch.uint16), ref_mid_mma.view(torch.uint16))
        assert torch.equal(out_mma_on.view(torch.uint16), ref_mma.view(torch.uint16))

    _capture_and_replay(
        lambda: (
            mma_on(x_mma, w_mma, mid_mma),
            tc_mma_on(mid_mma, w_mma2, out_mma_on),
        ),
        lambda: (mid_mma.zero_(), out_mma_on.zero_()),
        check_fn=_check_mma_replay,
    )


def test_mla_preparation_pdl_keys_invalidate_for_h24_decode_global_toggle_cpu(
    monkeypatch,
):
    import b12x._lib.utils.pdl as pdl_utils
    from b12x.attention.compressed_sparse_mla._preparation import (
        _compressed_sparse_mla_pdl_key,
    )
    from b12x.attention.sparse_mla._preparation import _sparse_mla_pdl_key

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 120)
    monkeypatch.delenv("B12X_MLA_DECODE_PDL", raising=False)
    monkeypatch.delenv("B12X_MLA_MERGE_PDL", raising=False)
    monkeypatch.delenv("B12X_MLA_PREFILL_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    k_cs_unset = _compressed_sparse_mla_pdl_key({"mode": "decode"}, None, 0)
    k_sp_unset = _sparse_mla_pdl_key(None, 0)

    # Toggling global B12X_SM120_CONSUMER_PDL=1 flips H24DecodeKernel (default=False)
    # from False -> True even when B12X_MLA_DECODE_PDL is unset; preparation keys MUST differ.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    k_cs_on = _compressed_sparse_mla_pdl_key({"mode": "decode"}, None, 0)
    k_sp_on = _sparse_mla_pdl_key(None, 0)

    assert k_cs_unset != k_cs_on
    assert k_sp_unset != k_sp_on


def test_mxfp8_tc_gemv_rhs_prefetch_ready_preparation_wiring_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public preparation entry points default rhs_prefetch_ready=False and wire opt-in True."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x._lib import compile_plan, program_cache
    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled import _epilogues as bs_epi
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_mod
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled import _tuning as bs_tuning
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.gemm.wo_projection import _tuning as wo_tuning
    from b12x.preparation import DetectedDevice, DeviceIdentity

    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _dev: False)
    monkeypatch.setenv("B12X_MXFP8_TC_GEMV_PDL", "1")
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")

    # 1. BlockscaledQuery, query_from_call, plan_regimes, and compile_packed.
    default_q = bs_tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
        activation_mode="a16",
    )
    optin_q = bs_tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
        activation_mode="a16",
        rhs_prefetch_ready=True,
    )
    assert default_q.rhs_prefetch_ready is False
    assert optin_q.rhs_prefetch_ready is True
    bs_tuning._validate_query(default_q, None)
    bs_tuning._validate_query(optin_q, None)
    with pytest.raises(TypeError, match="RHS prefetch readiness"):
        bs_tuning._validate_query(
            bs_tuning.BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=8,
                in_features=5120,
                padded_in_features=5120,
                out_features=1792,
                activation_mode="a16",
                rhs_prefetch_ready="yes",  # type: ignore[arg-type]
            ),
            None,
        )

    # query_from_call packed BF16 path defaults False, accepts opt-in True, rejects non-bool.
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    fake_rows = SimpleNamespace(
        values=torch.empty((1792, 5120), dtype=torch.float8_e4m3fn),
        scale_mma=torch.empty((1,), dtype=torch.uint8),
    )
    fake_mxfp8_w = MXFP8LinearWeight(
        weight=fake_rows,  # type: ignore[arg-type]
        in_features=5120,
        padded_in_features=5120,
        out_features=1792,
    )
    src_bf16 = torch.empty((8, 5120), dtype=torch.bfloat16)
    q_call_default = bs_prep.query_from_call(src_bf16, fake_mxfp8_w)
    q_call_optin = bs_prep.query_from_call(
        src_bf16, fake_mxfp8_w, rhs_prefetch_ready=True
    )
    assert q_call_default.rhs_prefetch_ready is False
    assert q_call_optin.rhs_prefetch_ready is True
    with pytest.raises(TypeError, match="RHS prefetch readiness"):
        bs_prep.query_from_call(src_bf16, fake_mxfp8_w, rhs_prefetch_ready=1)

    # plan_regimes preserves rhs_prefetch_ready across exact and capacity child plans.
    regimes = bs_prep.plan_regimes(optin_q, exact_m=(1, 4))
    assert all(
        child.query.rhs_prefetch_ready is True for child in regimes.variants.values()
    )
    regimes_default = bs_prep.plan_regimes(default_q, exact_m=(1, 4))
    assert all(
        child.query.rhs_prefetch_ready is False
        for child in regimes_default.variants.values()
    )

    # Heuristic no-plan execution (_ops._execute) constructs BlockscaledQuery with
    # rhs_prefetch_ready=False so unvalidated runtime weights stay PDL-safe.
    from b12x.gemm.blockscaled import _ops as bs_ops

    captured_heuristic_queries: list[bs_tuning.BlockscaledQuery] = []

    def fake_heuristic_plan(q, _dev):
        captured_heuristic_queries.append(q)
        raise StopIteration

    monkeypatch.setattr(bs_prep, "heuristic_plan", fake_heuristic_plan)
    with pytest.raises(StopIteration):
        bs_ops._execute(
            src_bf16,
            fake_rows.values,
            fake_rows.scale_mma,
            None,
            None,
            None,
            None,
            "none",
            None,
            0,
            "a16",
        )
    assert len(captured_heuristic_queries) == 1
    assert captured_heuristic_queries[0].rhs_prefetch_ready is False

    tc_calls: list[tuple[tuple, dict]] = []

    def fake_compile_mxfp8(*args, **kwargs):
        key = compile_plan.ProgramKey("cute", f"{len(tc_calls):064x}", "mxfp8")
        prog = compile_plan.CompiledCuTeProgram(lambda: None, key)
        fn = compile_plan.attach_programs(lambda *_a: None, prog)
        fn.use_dsmem = False
        tc_calls.append((args, kwargs))
        return fn

    monkeypatch.setattr(mxfp8_mod, "compile_mxfp8_tc_gemv", fake_compile_mxfp8)

    cfg_tc = bs_tuning.BlockscaledConfig(
        mode="a16", a16_backend="tc_gemv", split_k=1, mma_warps=4, tile_n=16
    )
    scope = program_cache.PreparationProgramCache()
    try:
        with scope.activate():
            progs_def = bs_prep.compile_packed(
                bs_prep._compile_query_payload(default_q),
                cfg_tc.to_dict(),
                None,
                None,
                0,
                188,
                (12, 0),
            )
            progs_opt = bs_prep.compile_packed(
                bs_prep._compile_query_payload(optin_q),
                cfg_tc.to_dict(),
                None,
                None,
                0,
                188,
                (12, 0),
            )
            assert progs_def["gemm"] is not progs_opt["gemm"]
            assert len(tc_calls) == 2
            assert tc_calls[0][1]["rhs_prefetch_ready"] is False
            assert tc_calls[1][1]["rhs_prefetch_ready"] is True
    finally:
        scope.clear()

    # 2. prepare_tc_gemv_rope defaults False, inherits plan.query, honors explicit bool overrides.
    rope_calls: list[tuple[tuple, dict]] = []

    def fake_compile_rope(*args, **kwargs):
        rope_calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(bs_epi, "compile_mxfp8_tc_gemv_rope", fake_compile_rope)
    monkeypatch.setattr(bs_epi, "load_programs", lambda _v: None)

    def _fake_plan(query):
        state = SimpleNamespace(
            config=cfg_tc,
            query=query,
            device=torch.device("cuda", 0),
            tc_flags=None,
        )
        return SimpleNamespace(prepared=SimpleNamespace(state=state))

    bs_epi.prepare_tc_gemv_rope(_fake_plan(default_q), head_dim=512)
    bs_epi.prepare_tc_gemv_rope(_fake_plan(optin_q), head_dim=512)
    bs_epi.prepare_tc_gemv_rope(
        _fake_plan(default_q), head_dim=512, rhs_prefetch_ready=True
    )
    bs_epi.prepare_tc_gemv_rope(
        _fake_plan(optin_q), head_dim=512, rhs_prefetch_ready=False
    )
    assert [kw["rhs_prefetch_ready"] for _, kw in rope_calls] == [
        False,
        True,
        True,
        False,
    ]
    with pytest.raises(TypeError, match="RHS prefetch readiness"):
        bs_epi.prepare_tc_gemv_rope(
            _fake_plan(default_q),
            head_dim=512,
            rhs_prefetch_ready=1,  # type: ignore[arg-type]
        )

    # 3. wo_projection.plan and compile_a16_wo_b default False and opt-in via invocation.
    caps = wo_prep.WOProjectionScratchCaps(
        device="cpu",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    wo_cfg = wo_tuning.WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=1,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    wo_plan_def = wo_prep.plan(caps, override=wo_cfg)
    wo_plan_opt = wo_prep.plan(
        caps, invocation={"rhs_prefetch_ready": True}, override=wo_cfg
    )
    assert wo_plan_def.query.rhs_prefetch_ready is False
    assert wo_plan_opt.query.rhs_prefetch_ready is True
    wo_tuning._validate_query(wo_plan_def.query, None)
    wo_tuning._validate_query(wo_plan_opt.query, None)
    with pytest.raises(TypeError, match="WO rhs_prefetch_ready"):
        wo_prep.plan(caps, invocation={"rhs_prefetch_ready": "yes"})
    with pytest.raises(TypeError, match="WO rhs_prefetch_ready"):
        wo_tuning._validate_query(
            wo_tuning.WoProjectionQuery(
                dtype="bfloat16",
                max_tokens=8,
                groups=2,
                group_width=4096,
                rank=1024,
                hidden=5120,
                rhs_prefetch_ready=1,  # type: ignore[arg-type]
            ),
            None,
        )
    with pytest.raises(TypeError, match="WO rhs_prefetch_ready"):
        wo_prep.compile_a16_wo_b(
            0,
            5120,
            2048,
            2048,
            8,
            1,
            4,
            16,
            rhs_prefetch_ready="yes",  # type: ignore[arg-type]
        )

    dev = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 188, "synthetic SM120"))
    jobs_def = wo_plan_def._compile_jobs(wo_cfg, dev)
    jobs_opt = wo_plan_opt._compile_jobs(wo_cfg, dev)
    assert len(jobs_def[1].args) == 9
    assert jobs_def[1].kwargs == ()
    assert len(jobs_opt[1].args) == 9
    assert jobs_opt[1].kwargs == (("rhs_prefetch_ready", True),)

    def fake_woa(*_args, **_kwargs):
        key = compile_plan.ProgramKey("cute", "f" * 64, "woa")
        prog = compile_plan.CompiledCuTeProgram(lambda: None, key)
        fn = compile_plan.attach_programs(lambda *_a: None, prog)
        fn.use_dsmem = False
        return fn

    monkeypatch.setattr(wo_tc, "compile_grouped_woa_tc_gemv", fake_woa)
    monkeypatch.setattr(wo_prep, "load_programs", lambda _v: None)

    tc_calls.clear()
    scope_wo = program_cache.PreparationProgramCache()
    try:
        with scope_wo.activate():
            def_job_b = jobs_def[1].invoke()
            opt_job_b = jobs_opt[1].invoke()
            def_mat = wo_plan_def._materialize(SimpleNamespace(config=wo_cfg), dev)
            opt_mat = wo_plan_opt._materialize(SimpleNamespace(config=wo_cfg), dev)
            assert def_mat.a16_wo_b is def_job_b
            assert opt_mat.a16_wo_b is opt_job_b
            assert def_job_b is not opt_job_b
            assert [kw["rhs_prefetch_ready"] for _, kw in tc_calls] == [False, True]
    finally:
        scope_wo.clear()


def test_mxfp8_tc_gemv_rhs_prefetch_ready_cache_normalization_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """use_pdl=False normalizes rhs_prefetch_ready=True/False to one cache entry; use_pdl=True separates them."""
    from contextlib import nullcontext

    from b12x._lib import compile_plan
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_mod

    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(mxfp8_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mxfp8_mod, "make_ptr", lambda *_a, **_kw: object())

    compiled_specs: list[tuple[str, int, str]] = []

    def fake_b12x_compile(_kernel, *_args, compile_spec=None, **_kwargs):
        idx = len(compiled_specs)
        compiled_specs.append(
            (compile_spec.kernel_id, compile_spec.version, compile_spec.hash_key)
        )
        return compile_plan.CompiledCuTeProgram(
            lambda *_a: None,
            compile_plan.ProgramKey("cute", f"{idx:064x}", compile_spec.kernel_id),
        )

    monkeypatch.setattr(mxfp8_mod, "b12x_compile", fake_b12x_compile)

    compile_mxfp8_tc_gemv.cache_clear()
    compile_mxfp8_tc_gemv_rope.cache_clear()
    try:
        fn_nopdl_f = compile_mxfp8_tc_gemv(
            0, 1792, 5120, 5120, 8, 1, 8, 16, use_pdl=False, rhs_prefetch_ready=False
        )
        fn_nopdl_t = compile_mxfp8_tc_gemv(
            0, 1792, 5120, 5120, 8, 1, 8, 16, use_pdl=False, rhs_prefetch_ready=True
        )
        assert fn_nopdl_t is fn_nopdl_f
        assert len(compiled_specs) == 1
        assert compiled_specs[0][:2] == ("gemm.blockscaled.mxfp8_tc_gemv", 22)

        fn_pdl_f = compile_mxfp8_tc_gemv(
            0, 1792, 5120, 5120, 8, 1, 8, 16, use_pdl=True, rhs_prefetch_ready=False
        )
        fn_pdl_t = compile_mxfp8_tc_gemv(
            0, 1792, 5120, 5120, 8, 1, 8, 16, use_pdl=True, rhs_prefetch_ready=True
        )
        assert fn_pdl_t is not fn_pdl_f
        assert len(compiled_specs) == 3
        assert compiled_specs[1] != compiled_specs[2]

        rope_nopdl_f = compile_mxfp8_tc_gemv_rope(
            0, 1024, 5120, 5120, 8, 1, 4, 16, use_pdl=False, rhs_prefetch_ready=False
        )
        rope_nopdl_t = compile_mxfp8_tc_gemv_rope(
            0, 1024, 5120, 5120, 8, 1, 4, 16, use_pdl=False, rhs_prefetch_ready=True
        )
        assert rope_nopdl_t is rope_nopdl_f
        assert len(compiled_specs) == 4
        assert compiled_specs[3][:2] == ("gemm.blockscaled.mxfp8_tc_gemv_rope", 16)

        rope_pdl_f = compile_mxfp8_tc_gemv_rope(
            0, 1024, 5120, 5120, 8, 1, 4, 16, use_pdl=True, rhs_prefetch_ready=False
        )
        rope_pdl_t = compile_mxfp8_tc_gemv_rope(
            0, 1024, 5120, 5120, 8, 1, 4, 16, use_pdl=True, rhs_prefetch_ready=True
        )
        assert rope_pdl_t is not rope_pdl_f
        assert len(compiled_specs) == 6
        assert compiled_specs[4] != compiled_specs[5]
    finally:
        compile_mxfp8_tc_gemv.cache_clear()
        compile_mxfp8_tc_gemv_rope.cache_clear()


@torch.inference_mode()
def test_mxfp8_tc_gemv_rhs_prefetch_ready_parity() -> None:
    """Verify rhs_prefetch_ready=True preserves 0-ULP parity, 0/10 delayed-activation
    corruptions, and distinct compile cache entries under consumer PDL."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(2029)

    # 1. 0-ULP parity for plain and fused-RoPE with rhs_prefetch_ready=True.
    m, n, k, sk = 8, 1792, 5120, 1
    x_src = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    x_buf = torch.empty_like(x_src)
    w, s = _make_mxfp8_weight(n, k, device, seed=601)
    out_off = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_pre = torch.empty_like(out_off)
    fn_off = compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 8, 16, use_pdl=False)
    fn_pre = compile_mxfp8_tc_gemv(
        ordinal, n, k, k, m, sk, 8, 16, use_pdl=True, rhs_prefetch_ready=True
    )
    fn_nopre = compile_mxfp8_tc_gemv(
        ordinal, n, k, k, m, sk, 8, 16, use_pdl=True, rhs_prefetch_ready=False
    )
    assert fn_pre is not fn_nopre
    fn_off(x_src, w, s, out_off, None, None, None)
    fn_pre(x_src, w, s, out_pre, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_pre.view(torch.uint16), out_off.view(torch.uint16))

    # 1b. Multi-M-tile parity (m=16, max_m_tiles=2 -> _load_weight_v8_u32_checked)
    #     and single pair-step boundary (k=1024, sk=1, warps=8 -> pair_steps=1).
    m_multi = 16
    x_multi = (torch.randn((m_multi, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    out_m_off = torch.empty((m_multi, n), dtype=torch.bfloat16, device=device)
    out_m_pre = torch.empty_like(out_m_off)
    compile_mxfp8_tc_gemv(ordinal, n, k, k, m_multi, sk, 8, 16, use_pdl=False)(
        x_multi, w, s, out_m_off, None, None, None
    )
    compile_mxfp8_tc_gemv(
        ordinal, n, k, k, m_multi, sk, 8, 16, use_pdl=True, rhs_prefetch_ready=True
    )(x_multi, w, s, out_m_pre, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_m_pre.view(torch.uint16), out_m_off.view(torch.uint16))

    k_ps1, n_ps1 = 1024, 1024
    x_ps1 = (torch.randn((m, k_ps1), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    w_ps1, s_ps1 = _make_mxfp8_weight(n_ps1, k_ps1, device, seed=603)
    out_ps1_off = torch.empty((m, n_ps1), dtype=torch.bfloat16, device=device)
    out_ps1_pre = torch.empty_like(out_ps1_off)
    compile_mxfp8_tc_gemv(ordinal, n_ps1, k_ps1, k_ps1, m, 1, 8, 16, use_pdl=False)(
        x_ps1, w_ps1, s_ps1, out_ps1_off, None, None, None
    )
    compile_mxfp8_tc_gemv(
        ordinal,
        n_ps1,
        k_ps1,
        k_ps1,
        m,
        1,
        8,
        16,
        use_pdl=True,
        rhs_prefetch_ready=True,
    )(x_ps1, w_ps1, s_ps1, out_ps1_pre, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_ps1_pre.view(torch.uint16), out_ps1_off.view(torch.uint16))

    # 2. Delayed activation producer must have 0/10 corruptions when RHS is static.
    x_nbytes = x_src.numel() * x_src.element_size()
    grid = (triton.cdiv(x_nbytes, 1024),)
    _verify_delayed_pdl_graph(
        device,
        poison_fn=lambda: (x_buf.zero_(), out_pre.zero_()),
        run_body=lambda: (
            _delayed_copy_u8[grid](
                x_src.view(torch.uint8).view(-1),
                x_buf.view(torch.uint8).view(-1),
                x_nbytes,
                DELAY_NS=300_000,
                launch_pdl=True,
            ),
            fn_pre(x_buf, w, s, out_pre, None, None, None),
        ),
        check_fn=lambda: torch.equal(
            out_pre.view(torch.uint16), out_off.view(torch.uint16)
        ),
        label="mxfp8_rhs_prefetch_delayed_act",
    )

    # 3. Fused-RoPE parity with rhs_prefetch_ready=True.
    nr, sk_r = 1024, 2
    wr, sr = _make_mxfp8_weight(nr, k, device, seed=602)
    cs = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, nr, sk_r) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(nr, sk_r) // 4, dtype=torch.uint32, device=device
    )
    out_r_off = torch.empty((m, nr), dtype=torch.bfloat16, device=device)
    out_r_pre = torch.empty_like(out_r_off)
    compile_mxfp8_tc_gemv_rope(ordinal, nr, k, k, m, sk_r, 4, use_pdl=False)(
        x_src, wr, sr, out_r_off, cs, sc, fl, None
    )
    fl.zero_()
    compile_mxfp8_tc_gemv_rope(
        ordinal, nr, k, k, m, sk_r, 4, use_pdl=True, rhs_prefetch_ready=True
    )(x_src, wr, sr, out_r_pre, cs, sc, fl, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_r_pre.view(torch.uint16), out_r_off.view(torch.uint16))


@torch.inference_mode()
def test_mxfp8_tc_gemv_rhs_prefetch_ready_sass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rhs_prefetch_ready=True emits pre-ACQBULK weight/scale LDGs with zero LDG.E.CONSTANT."""
    device = _require_sm120()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")
    ordinal = int(device.index or 0)
    cache_dir = tmp_path / "mxfp8_prefetch_sass"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    compile_mxfp8_tc_gemv.cache_clear()
    try:
        compile_mxfp8_tc_gemv(
            ordinal,
            1792,
            5120,
            5120,
            8,
            1,
            8,
            16,
            use_pdl=True,
            rhs_prefetch_ready=True,
        )
    finally:
        clear_compile_cache()
        compile_mxfp8_tc_gemv.cache_clear()

    objs = sorted(cache_dir.rglob("*.o"))
    assert objs, "expected compiled object for rhs_prefetch_ready=True"
    ldg_re = re.compile(r"\b(LDG|UTMALDG|LDGSTS)\b")
    found_pre_acq = False
    for obj in objs:
        for cubin in _extract_em_cuda_cubins(obj):
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                sass = subprocess.check_output([cuobjdump, "-sass", tf.name], text=True)
            for block in re.split(r"(?=Function\s*:\s*)", sass):
                if not re.search(r"Function\s*:\s*(\S+)", block):
                    continue
                acq_seen = False
                before_acq = 0
                for line in block.splitlines():
                    if "ACQBULK" in line:
                        acq_seen = True
                    if ldg_re.search(line):
                        assert "CONSTANT" not in line, (
                            f"non-coherent LDG.E.CONSTANT found: {line.strip()}"
                        )
                        if not acq_seen:
                            before_acq += 1
                assert acq_seen, "missing ACQBULK in rhs_prefetch_ready=True SASS"
                if before_acq > 0:
                    found_pre_acq = True
    assert found_pre_acq, (
        "expected pre-ACQBULK weight/scale LDGs with rhs_prefetch_ready=True"
    )
