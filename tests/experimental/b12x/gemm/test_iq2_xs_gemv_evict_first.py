"""Tests for L2::evict_first weight and scale streaming in IQ2XSGemv."""

from __future__ import annotations

import ast
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

_KERNEL_PATH = (
    Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "gemm"
    / "blockscaled"
    / "_iq2_xs_gemv.py"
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
            raise AssertionError(f"Class {class_name!r} not found in {_KERNEL_PATH}")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or _KERNEL_PATH}")


def test_iq2_xs_gemv_streams_descriptors_and_metadata_while_caching_lut_and_source():
    source = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for helper_name, expected_inst in (
        ("_ld_global_evict_first_u8", "ld.global.L2::cache_hint.u8"),
        ("_ld_global_evict_first_u16", "ld.global.L2::cache_hint.u16"),
        ("_ld_global_evict_first_v2_u32", "ld.global.L2::cache_hint.v2.u32"),
    ):
        fn = _find_func(tree, helper_name)
        seg = ast.get_source_segment(source, fn) or ""
        assert "createpolicy.fractional.L2::evict_first.b64" in seg
        assert expected_inst in seg
        assert "has_side_effects=True" in seg

    decode_seg = ast.get_source_segment(source, _find_func(tree, "_decode_eight")) or ""
    assert "ld.global.nc.v4.u32" in decode_seg
    assert "evict_first" not in decode_seg

    kernel_fn = _find_func(tree, "kernel", class_name="IQ2XSGemv")
    direct_subscripts = [
        node.value.id
        for node in ast.walk(kernel_fn)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in ("descriptors", "metadata")
    ]
    assert direct_subscripts == [], (
        f"Found unhinted direct subscript loads on {direct_subscripts}"
    )

    called = [
        node.func.id
        for node in ast.walk(kernel_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "_ld_global_evict_first_u8" in called
    assert "_ld_global_evict_first_u16" in called
    assert "_ld_global_evict_first_v2_u32" in called
    assert "_dot_bf16x8" in called


@pytest.mark.parametrize("codec", ["nrv2_g16", "q8_0", "iq2_xs", "iq2_xxs"])
def test_iq2_xs_gemv_compiled_sass_emits_evict_first_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    codec: str,
):
    from b12x._lib.compiler import clear_compile_cache
    from b12x.gemm.blockscaled._iq2_xs_gemv import compile_gemv
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    clear_compile_cache()
    try:
        compile_gemv(0, 16384, 4096, 4, codec=codec)
        objs = sorted(tmp_path.rglob("*.o"))
        assert len(objs) == 1, f"Expected 1 compiled object, got {len(objs)}"
        cubins = _extract_em_cuda_cubins(objs[0])
        assert cubins, f"No EM_CUDA cubin in {objs[0]}"
        for cubin in cubins:
            with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                tf.write(cubin)
                cubin_path = Path(tf.name)
            try:
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
            finally:
                cubin_path.unlink(missing_ok=True)
            assert "STACK:0" in res, f"Unexpected stack usage for {codec}:\n{res}"
            desc_loads = [
                line
                for line in sass.splitlines()
                if re.search(r"\bLDG\.E\.(?:U8|U16|64)\b", line) and "desc[UR" in line
            ]
            assert len(desc_loads) >= 2, (
                f"Expected >=2 LDG.E.* desc[UR] evict-first loads for {codec}, "
                f"got {len(desc_loads)}"
            )
    finally:
        clear_compile_cache()


@pytest.mark.parametrize(
    ("codec", "rows", "n", "k", "tile_m", "has_global_scale"),
    [
        ("nrv2", 1, 256, 512, 1, False),
        ("nrv2_g16", 4, 256, 512, 4, True),
        ("nrv2_g32", 6, 136, 512, 4, False),
        ("q8_0", 2, 256, 512, 4, False),
        ("iq2_xs", 2, 256, 512, 4, False),
        ("iq2_xxs", 2, 136, 512, 4, False),
    ],
)
def test_iq2_xs_gemv_streaming_gpu_parity_and_cudagraph(
    codec: str,
    rows: int,
    n: int,
    k: int,
    tile_m: int,
    has_global_scale: bool,
):
    import torch

    from b12x._lib.quant.block_codec import NRV2_DENSE_CODECS, prq_group_size
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._iq2_xs_gemv import compile_gemv
    from b12x.testing.iq2_xs_reference import dequantize_blocks
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda")
    torch.manual_seed(303 + n + rows)
    source = torch.randn(rows, k, device=device, dtype=torch.bfloat16) * 0.1
    alpha = (
        torch.tensor([0.75], device=device, dtype=torch.float32)
        if has_global_scale
        else None
    )

    if codec in NRV2_DENSE_CODECS:
        gs = prq_group_size(codec)
        gen = torch.Generator().manual_seed(303 + n)
        seeds = torch.randint(
            0, 65536, (n, k // 8), dtype=torch.int64, generator=gen
        ).to(torch.uint16)
        idx = torch.arange(n * (k // gs)).reshape(n, k // gs)
        scales = torch.where(idx % 2 == 0, 0.03125, -0.0625).to(torch.float8_e4m3fn)
        words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
        codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
        fp4_lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )
        dense_w = (fp4_lut[codes] * scales.float().repeat_interleave(gs, dim=1)).to(
            device=device, dtype=torch.float32
        )
        packed = blockscaled.pack_weight(
            seeds.to(device), scales.to(device), recipe=codec
        )
        values, metadata = packed.values, packed.metadata
        lut = metadata
    else:
        block_size = 32 if codec == "q8_0" else 256
        block_bytes = 34 if codec == "q8_0" else 66 if codec == "iq2_xxs" else 74
        gen = torch.Generator().manual_seed(472 + n)
        raw = torch.randint(
            0, 256, (n, k // block_size, block_bytes), dtype=torch.uint8, generator=gen
        )
        base = torch.randn((n, k // block_size, 1), generator=gen).half() / 128
        raw[..., :2] = base.contiguous().view(torch.uint8)
        packed = blockscaled.pack_weight(raw.to(device), recipe=codec)
        values, metadata = packed.values, packed.metadata
        from b12x._lib.quant.block_codec import IQ2_CODECS
        from b12x._lib.quant.iq2_xs import iq2_xs_execution_lut

        lut = (
            iq2_xs_execution_lut(device, prepare=True, codec=codec)
            if codec in IQ2_CODECS
            else metadata
        )
        dense_w = dequantize_blocks(raw).to(device=device, dtype=torch.float32)

    ref = (source.float() @ dense_w.t()) * (alpha.item() if alpha is not None else 1.0)
    ref = ref.to(torch.bfloat16)

    runner = compile_gemv(
        0, n, k, tile_m, codec=codec, has_global_scale=has_global_scale
    )
    out_eager = torch.full((rows, n), float("nan"), device=device, dtype=torch.bfloat16)
    out_graph = torch.full((rows, n), float("nan"), device=device, dtype=torch.bfloat16)

    runner(source, values, lut, metadata, out_eager, alpha, None)
    torch.cuda.synchronize()
    assert torch.isfinite(out_eager).all()
    torch.testing.assert_close(out_eager, ref, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(source, values, lut, metadata, out_graph, alpha, None)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph.view(torch.uint16), out_eager.view(torch.uint16))
