"""Prepared MXFP8 quantization preserves values and both scale storage forms."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.intrinsics.reference import (
    as_grouped_scale_view_mx,
    quantize_grouped_mxfp8_torch,
    swizzle_block_scale,
)
from b12x.preparation import PreparedCall, PreparationSession
from b12x.quantization import mxfp8
from ..conftest import require_b12x


def test_dense_rows_public_storage_and_scale_floor_contract():
    from dataclasses import replace
    from b12x.quantization.mxfp8._tuning import TUNING

    assert mxfp8.dense_rows_storage_shapes(8, 1280) == (
        (8, 1280),
        (1, 8, 40),
        (1, 1, 10, 32, 4, 4),
    )
    with pytest.raises(ValueError, match="divisible by 128"):
        mxfp8.dense_rows_storage_shapes(8, 96)
    base = mxfp8.Mxfp8Query(
        rows=8,
        columns=1280,
        dtype="bfloat16",
        value_order="linear",
        scale_rows_layout="grouped",
        scale_rows_storage="float8_e8m0fnu",
        scale_mma_layout="dense_gemm_swizzled",
        scale_mma_storage="float8_e8m0fnu",
        min_amax=1e-4,
    )
    TUNING.validate_query(base, None)
    TUNING.validate_query(replace(base, release_dependents=True), None)
    with pytest.raises(ValueError, match="min_amax"):
        TUNING.validate_query(replace(base, min_amax=1e-5), None)
    with pytest.raises(TypeError, match="dependent release"):
        TUNING.validate_query(replace(base, release_dependents=1), None)


@pytest.mark.parametrize("rows", (1, 7, 8))
def test_prepared_dense_rows_keep_reference_floor(rows):
    device = require_b12x()
    k = 1280
    source = torch.zeros((rows, k), dtype=torch.bfloat16, device=device)
    source[:, :32] = torch.tensor(2e-5, dtype=torch.bfloat16, device=device)
    source[:, 64:96] = torch.linspace(-0.125, 0.125, 32, device=device).bfloat16()
    shapes = mxfp8.dense_rows_storage_shapes(rows, k)
    bases = (
        torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
        torch.empty(shapes[1], dtype=torch.uint8, device=device),
        torch.empty(shapes[2], dtype=torch.uint8, device=device),
    )
    output = mxfp8.dense_rows_from_bases(*bases)
    physical = mxfp8.dense_scale_storage(output.scale_mma)
    assert physical.shape == bases[2].shape
    assert physical.is_contiguous() and physical.data_ptr() == bases[2].data_ptr()
    rebuilt = mxfp8.dense_rows_from_bases(bases[0], bases[1], physical)
    assert rebuilt.scale_mma.data_ptr() == output.scale_mma.data_ptr()
    with pytest.raises(ValueError, match="canonical layout"):
        mxfp8.dense_scale_storage(output.scale_mma.transpose(0, 1))
    query = mxfp8.query_from_call(
        source,
        output.values,
        output.scale_rows,
        output.scale_mma,
        min_amax=1e-4,
    )
    declaration = mxfp8.plan(query)
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="floored-rows",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            source, output.values, output.scale_rows, output.scale_mma
                        ),
                        owners=bases,
                    ),
                ),
            )
        )
        mxfp8.quantize_rows(
            source,
            output.values,
            output.scale_rows,
            output.scale_mma,
            plan=declaration,
        )
    blocks = source.float().view(rows, k // 32, 32)
    ratio = blocks.abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scale = (exponent << 23).view(torch.float32)
    expected = (blocks / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(
        output.values.view(torch.uint8),
        expected.view(rows, k).view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        output.scale_rows.view(torch.uint8)[0], exponent.to(torch.uint8), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("scale_storage", (torch.float8_e8m0fnu, torch.uint8))
def test_quantize_rows_matches_oracle_and_dequantizes(dtype, scale_storage):
    require_b12x()
    torch.manual_seed(20260715)
    rows, columns = 5, 256
    source = (torch.randn((rows, columns), device="cuda", dtype=dtype) / 4).contiguous()
    expected_values, expected_mma = quantize_grouped_mxfp8_torch(
        source.unsqueeze(0),
        torch.tensor([rows], dtype=torch.int32, device=source.device),
    )
    padded_rows, padded_groups = 128, columns // 32
    expected_rows = (
        expected_mma.view(torch.uint8)
        .permute(5, 2, 1, 0, 4, 3)
        .contiguous()
        .view(
            1,
            padded_rows,
            padded_groups,
        )[0, :rows]
        .contiguous()
    )
    padded = torch.full(
        (1, padded_rows, padded_groups), 127, dtype=torch.uint8, device=source.device
    )
    padded[:, :rows].copy_(expected_rows)
    expected_mma = as_grouped_scale_view_mx(swizzle_block_scale(padded), rows, columns)
    values = torch.empty(
        (rows, columns), device=source.device, dtype=torch.float8_e4m3fn
    )
    scale_rows = torch.empty(
        (rows, columns // 32), device=source.device, dtype=scale_storage
    )
    storage = torch.full(
        (1, padded_rows, padded_groups), 127, device=source.device, dtype=torch.uint8
    )
    scale_mma = as_grouped_scale_view_mx(storage, rows, columns)
    if scale_storage == torch.uint8:
        scale_mma = scale_mma.view(torch.uint8)

    query = mxfp8.query_from_call(source, values, scale_rows, scale_mma)
    declaration = mxfp8.plan(query)
    request = declaration.request(
        name="rows",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(source, values, scale_rows, scale_mma)
        ),
    )
    with PreparationSession(device=source.device) as session:
        session.prepare((request,))
        mxfp8.quantize_rows(source, values, scale_rows, scale_mma, plan=declaration)
        torch.testing.assert_close(
            values.view(torch.uint8), expected_values[:, :, 0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            scale_rows.view(torch.uint8), expected_rows, rtol=0, atol=0
        )
        torch.testing.assert_close(
            scale_mma.view(torch.uint8), expected_mma.view(torch.uint8), rtol=0, atol=0
        )
        dequantized = values.float() * torch.exp2(
            scale_rows.view(torch.uint8).float() - 127
        ).repeat_interleave(32, dim=1)
        assert (dequantized - source.float()).abs().max().item() < 0.05


def _reference_mxfp8_rows_and_mma(
    source: torch.Tensor,
    *,
    zero_scale_byte: int = 127,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, k = source.shape
    groups_k = k // 32
    blocks = source.float().view(rows, groups_k, 32)
    max_abs = blocks.abs().amax(-1)
    ratio = max_abs * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = torch.where(
        max_abs == 0.0, torch.full_like(exponent, zero_scale_byte), exponent
    )
    scale = (exponent << 23).view(torch.float32)
    values = (
        (blocks / scale[..., None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(rows, k)
    )
    values = torch.where(
        (max_abs == 0.0).repeat_interleave(32, dim=1),
        torch.zeros_like(values),
        values,
    )
    scale_rows = exponent.to(torch.uint8)
    m_tiles = (rows + 127) // 128
    k_tiles = (groups_k + 3) // 4
    padded = torch.full(
        (m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8, device=source.device
    )
    padded[:rows, :groups_k].copy_(scale_rows)
    scale_mma = (
        padded.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return values, scale_rows, scale_mma


def test_supports_swiglu_quant_mtail_127_exported():
    from b12x._lib.quant import mxfp8_rows
    from b12x.gemm import blockscaled

    assert mxfp8_rows.SUPPORTS_SWIGLU_QUANT_MTAIL_127 is True
    assert blockscaled.SUPPORTS_SWIGLU_QUANT_MTAIL_127 is True


@pytest.mark.parametrize("m", (1, 33, 128, 129, 513))
@pytest.mark.parametrize("subgroup_width", (0, 4, 8))
def test_mxfp8_rows_mtail_and_ktail_127_poison_and_parity(m: int, subgroup_width: int):
    """Non-aligned M-tail and non-128-aligned K-tail (k=576) overwrite 0xAA poison with 127."""
    from b12x._lib.quant.mxfp8_rows import (
        _get_compiled_mxfp8_rows_quant,
        quantize_mxfp8_rows_cute,
    )

    device = require_b12x()
    k = 576  # groups_k = 18 -> groups_k % 4 == 2 (partial K-tail)
    groups_k = k // 32
    m_tiles = (m + 127) // 128
    k_tiles = (groups_k + 3) // 4
    mma_bytes = m_tiles * k_tiles * 512

    torch.manual_seed(20261214 + m * 17 + subgroup_width)
    source = (
        torch.randn((m, k), device=device, dtype=torch.bfloat16) / 4.0
    ).contiguous()
    source[0, :32] = 0
    ref_values, ref_scale_rows, ref_scale_mma = _reference_mxfp8_rows_and_mma(
        source, zero_scale_byte=127
    )

    # Direct launch covering all subgroup_width specializations (0, 4, 8).
    values = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.full((m, groups_k), 0xAA, dtype=torch.uint8, device=device)
    scale_mma = torch.full((mma_bytes,), 0xAA, dtype=torch.uint8, device=device)
    threads = 128 if subgroup_width == 8 else 256
    launcher = _get_compiled_mxfp8_rows_quant(
        k,
        torch.bfloat16,
        subgroup_width,
        threads,
        "linear",
        write_scale_rows=True,
        device_ordinal=device.index,
    )
    launcher(source, values, scale_rows, scale_mma)
    torch.cuda.synchronize()

    assert int((scale_mma == 0xAA).sum().item()) == 0
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scale_rows, ref_scale_rows)
    assert torch.equal(scale_mma, ref_scale_mma)

    # Public quantize_mxfp8_rows_cute entry point (subgroup_width 4 and 8 via expected_m).
    if subgroup_width in (4, 8):
        values_pub = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
        scale_mma_pub = torch.full((mma_bytes,), 0xAA, dtype=torch.uint8, device=device)
        quantize_mxfp8_rows_cute(
            source,
            values_pub,
            None,
            scale_mma_pub,
            expected_m=16 if subgroup_width == 4 else 8,
        )
        torch.cuda.synchronize()
        assert int((scale_mma_pub == 0xAA).sum().item()) == 0
        assert torch.equal(values_pub.view(torch.uint8), ref_values.view(torch.uint8))
        assert torch.equal(scale_mma_pub, ref_scale_mma)


@pytest.mark.parametrize("m", (1, 33, 128, 129, 513))
@pytest.mark.parametrize("subgroup_width", (4, 8))
def test_swiglu_mxfp8_rows_mtail_and_ktail_127_poison_and_parity(
    m: int, subgroup_width: int
):
    """SwiGLU MXFP8 quantizer overwrites 0xAA M-tail and K-tail poison with 127 at 0-ULP."""
    from b12x._lib.quant.mxfp8_rows import swiglu_quantize_mxfp8_rows_cute
    from b12x.norm import hyperconnection

    device = require_b12x()
    k = 576  # groups_k = 18 -> groups_k % 4 == 2 (partial K-tail)
    groups_k = k // 32
    m_tiles = (m + 127) // 128
    k_tiles = (groups_k + 3) // 4
    mma_bytes = m_tiles * k_tiles * 512

    torch.manual_seed(20261299 + m * 23 + subgroup_width)
    gate_up = (
        torch.randn((m, 2 * k), device=device, dtype=torch.bfloat16) * 1.5
    ).contiguous()
    gate_up[0, :32] = 0
    gate_up[0, k : k + 32] = 0

    # Independent BF16-rounded SwiGLU intermediate + reference MXFP8 quantization.
    inter = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    hc_plan = hyperconnection.plan(
        hyperconnection.Caps(device=device, max_tokens=m, hidden_size=k),
        invocation={"operation": "swiglu", "limit": 7.0, "round_silu": False},
    )
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                hc_plan.request(
                    name="ref.swiglu",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.launch(gate_up, gate_up, inter)
                    ),
                ),
            )
        )
        hyperconnection.run_swiglu(
            gate_up, limit=7.0, round_silu=False, out=inter, plan=hc_plan
        )
    ref_values, ref_scale_rows, ref_scale_mma = _reference_mxfp8_rows_and_mma(inter)

    values = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.full((m, groups_k), 0xAA, dtype=torch.uint8, device=device)
    scale_mma = torch.full((mma_bytes,), 0xAA, dtype=torch.uint8, device=device)
    swiglu_quantize_mxfp8_rows_cute(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        limit=7.0,
        round_silu=False,
        expected_m=16 if subgroup_width == 4 else 8,
    )
    torch.cuda.synchronize()

    assert int((scale_mma == 0xAA).sum().item()) == 0
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scale_rows, ref_scale_rows)
    assert torch.equal(scale_mma, ref_scale_mma)
