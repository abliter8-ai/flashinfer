"""SM120/SM121 NVFP4MultiRowTCGemvKernel parity, contract, and CUDA-graph tests."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled import _preparation
from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
    effective_nvfp4_tc_gemv_chunk_k,
    effective_nvfp4_tc_gemv_warps,
    nvfp4_tc_gemv_workspace_bytes,
)
from b12x.gemm.blockscaled._tuning import (
    TUNING,
    BlockscaledConfig,
    BlockscaledQuery,
    nvfp4_a16_tc_gemv_eligible,
)
from b12x.preparation import DeviceIdentity
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)

IDENTITY_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
IDENTITY_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _assert_bf16_parity(
    actual: torch.Tensor, tma_ref: torch.Tensor, fp32_ref: torch.Tensor
) -> None:
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    assert_close(actual, fp32_ref)
    assert_close(actual, tma_ref.float())
    # Exact W4A16 BF16 arithmetic: compare per-element ULP distance against TMA A16.
    diff_ulp = (
        actual.view(torch.int16).to(torch.int32)
        - tma_ref.view(torch.int16).to(torch.int32)
    ).abs()
    # Allow at most 1-2 BF16 ULPs from FP32 K-reduction summation order differences
    # (and check relative error vs FP32 oracle is strictly within BF16 precision).
    rel_err = torch.linalg.vector_norm(
        actual.float() - fp32_ref
    ) / torch.linalg.vector_norm(fp32_ref).clamp_min(1e-12)
    tma_rel_err = torch.linalg.vector_norm(
        tma_ref.float() - fp32_ref
    ) / torch.linalg.vector_norm(fp32_ref).clamp_min(1e-12)
    assert float(rel_err) <= max(float(tma_rel_err) * 1.5 + 1e-4, 0.004)
    assert int(diff_ulp.max()) <= 2 or float(rel_err) < 0.002


@pytest.mark.parametrize("identity", [IDENTITY_SM120, IDENTITY_SM121])
def test_nvfp4_tc_gemv_tuning_contracts_and_defaults(identity):
    # M <= 80 without activation scale -> defaults to tc_gemv.
    for m in (1, 7, 8, 14, 16, 28, 32, 64, 80):
        q = BlockscaledQuery(
            recipe="nvfp4",
            num_tokens=m,
            in_features=5120,
            padded_in_features=5120,
            out_features=32320,
            activation_mode="auto",
            activation_scale_available=False,
        )
        assert nvfp4_a16_tc_gemv_eligible(q, identity)
        cfg = TUNING.default_config(q, identity)
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        TUNING.validate_config(q, cfg, identity)

    # M <= 8 with activation scale and mode="auto" -> automatic A16 -> tc_gemv.
    q_m8 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=8,
        in_features=5120,
        padded_in_features=5120,
        out_features=5120,
        activation_mode="auto",
        activation_scale_available=True,
    )
    assert TUNING.default_config(q_m8, identity).a16_backend == "tc_gemv"

    # M = 9 with activation scale and mode="auto" -> stays quantized.
    q_m9 = replace(q_m8, num_tokens=9)
    assert TUNING.default_config(q_m9, identity).mode == "quantized"

    # M = 81 -> falls back to TMA DenseGemmKernel.
    q_m81 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=81,
        in_features=5120,
        padded_in_features=5120,
        out_features=32320,
        activation_mode="a16",
    )
    assert not nvfp4_a16_tc_gemv_eligible(q_m81, identity)
    assert TUNING.default_config(q_m81, identity).a16_backend == "auto"

    # Non-K64-aligned K=96 -> ineligible for tc_gemv, falls back to TMA.
    q_k96 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=8,
        in_features=96,
        padded_in_features=96,
        out_features=136,
        activation_mode="a16",
    )
    assert not nvfp4_a16_tc_gemv_eligible(q_k96, identity)
    assert TUNING.default_config(q_k96, identity).a16_backend == "auto"

    # On SM120, default effort keeps quantized + tc_gemv; on SM121 automatic-A16
    # shapes (1024 <= N < 24576, padded K >= 1024), default effort prunes
    # quantized and TMA A16 to tc_gemv while audit retains all three.
    default_choices = [c for _, c in TUNING.choices(q_m8, identity)]
    if identity == IDENTITY_SM121:
        assert not any(c.mode == "quantized" for c in default_choices)
    else:
        assert any(c.mode == "quantized" for c in default_choices)
    assert any(c.mode == "a16" and c.a16_backend == "tc_gemv" for c in default_choices)
    assert not any(c.mode == "a16" and c.a16_backend == "auto" for c in default_choices)

    audit_choices = [
        c for _, c in TUNING.choices(replace(q_m8, autotune_effort="audit"), identity)
    ]
    assert any(c.mode == "quantized" for c in audit_choices)
    assert any(c.mode == "a16" and c.a16_backend == "tc_gemv" for c in audit_choices)
    assert any(c.mode == "a16" and c.a16_backend == "auto" for c in audit_choices)
    for c in audit_choices:
        TUNING.validate_config(q_m8, c, identity)

    # Chunk-K and warp selection checks.
    assert effective_nvfp4_tc_gemv_chunk_k(5120, 1, 4, 16) == 256
    assert effective_nvfp4_tc_gemv_chunk_k(5120, 1, 8, 16) == 128
    assert effective_nvfp4_tc_gemv_chunk_k(5120, 4, 4, 16) == 64
    assert effective_nvfp4_tc_gemv_chunk_k(192, 1, 4, 16) == 64
    assert effective_nvfp4_tc_gemv_chunk_k(5120, 1, 4, 64) == 256
    assert effective_nvfp4_tc_gemv_chunk_k(640, 1, 4, 64) == 128
    assert effective_nvfp4_tc_gemv_warps(5120, 4, 4, 16) == 4
    assert effective_nvfp4_tc_gemv_warps(512, 4, 2, 16) == 2
    assert effective_nvfp4_tc_gemv_warps(5120, 1, 4, 64) == 4

    # Workspace validation rejects undersized split-K buffer.
    split_cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    needed = nvfp4_tc_gemv_workspace_bytes(8, 5120, 4, 16)
    TUNING.validate_config(replace(q_m8, workspace_nbytes=needed), split_cfg, identity)
    with pytest.raises(ValueError, match="workspace"):
        TUNING.validate_config(
            replace(q_m8, workspace_nbytes=needed - 1), split_cfg, identity
        )


@pytest.mark.parametrize("m", [1, 2, 4, 7, 8, 13, 16, 24, 32])
@pytest.mark.parametrize("tile_n", [16, 32, 64])
@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_nvfp4_tc_gemv_parity_rows_and_splits(m, tile_n, split_k):
    require_b12x()
    torch.manual_seed(1200 + m * 31 + tile_n * 7 + split_k)
    n, k = 384, 512
    weight, decoded, _ = make_weight("nvfp4", n, k)
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    fp32_ref = source.float() @ decoded.T

    tma_cfg = BlockscaledConfig(mode="a16", tile_m=16, tile_n=64, tile_k=128, split_k=1)
    with prepared_execution(
        source, weight, activation_mode="a16", expected_m=m, config=tma_cfg
    ) as (_, tma_plan):
        tma_out = blockscaled.mm(source, weight, plan=tma_plan)

    warps = 4 if tile_n == 64 else (2 if (k // 64) // split_k <= 4 else 4)
    tc_cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    ws = make_workspace(
        source, weight, activation_mode="a16", out=out, expected_m=m, config=tc_cfg
    )
    ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        out=out,
        workspace=ws,
        expected_m=m,
        config=tc_cfg,
    ) as (_, tc_plan):
        actual = blockscaled.mm(source, weight, out=out, workspace=ws, plan=tc_plan)
        assert actual.data_ptr() == out.data_ptr()
        _assert_bf16_parity(actual, tma_out, fp32_ref)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (7, 32320, 5120),
        (14, 32320, 5120),
        (28, 32320, 5120),
        (1, 38720, 4096),
        (8, 38720, 4096),
        (16, 2048, 2560),
        (8, 4096, 1344),
        (16, 1024, 1344),
        (4, 5120, 5120),
        (13, 136, 192),
        (3, 40, 64),
    ],
)
def test_nvfp4_tc_gemv_production_and_edge_shapes(m, n, k):
    require_b12x()
    torch.manual_seed(4200 + m + n + k)
    weight, decoded, _ = make_weight("nvfp4", n, k)
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
    fp32_ref = source.float() @ decoded.T

    tma_cfg = BlockscaledConfig(mode="a16", tile_m=16, tile_n=128, tile_k=64, split_k=1)
    with prepared_execution(
        source, weight, activation_mode="a16", expected_m=m, config=tma_cfg
    ) as (_, tma_plan):
        tma_out = blockscaled.mm(source, weight, plan=tma_plan)

    with prepared_execution(source, weight, activation_mode="a16", expected_m=m) as (
        _,
        default_plan,
    ):
        assert default_plan.selection.config.a16_backend == "tc_gemv"
        actual = blockscaled.mm(source, weight, plan=default_plan)
        _assert_bf16_parity(actual, tma_out, fp32_ref)


@pytest.mark.parametrize("kind", ["multiplier", "reciprocal"])
@pytest.mark.parametrize("tile_n", [16, 64])
@pytest.mark.parametrize("split_k", [1, 4])
def test_nvfp4_tc_gemv_global_scale_kind_and_live_mutation(kind, tile_n, split_k):
    require_b12x()
    torch.manual_seed(7711)
    m, n, k = 7, 512, 1024
    weight, decoded, storage = make_weight("nvfp4", n, k)
    saved_scales = storage.view(torch.uint8).clone()
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    global_scale = (
        weight.global_scale.clone()
        if kind == "multiplier"
        else weight.global_scale.reciprocal().clone()
    )
    w_kind = blockscaled.pack_weight(
        weight.values,
        storage,
        recipe="nvfp4",
        global_scale=global_scale,
        global_scale_kind=kind,
    )
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    ws = make_workspace(
        source, w_kind, activation_mode="a16", out=out, expected_m=m, config=cfg
    )
    with prepared_execution(
        source,
        w_kind,
        activation_mode="a16",
        out=out,
        workspace=ws,
        expected_m=m,
        config=cfg,
    ) as (_, plan):
        blockscaled.mm(source, w_kind, out=out, workspace=ws, plan=plan)
        assert_close(out, source.float() @ decoded.T)

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("nvfp4 tc_gemv graph capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, w_kind, out=out, workspace=ws, plan=plan)
            pointers = (source.data_ptr(), out.data_ptr(), ws.data_ptr())
            scale_factor = 1.0
            for step in range(4):
                source.normal_()
                if step > 0:
                    global_scale.mul_(0.5)
                    scale_factor = scale_factor * (0.5 if kind == "multiplier" else 2.0)
                ws.fill_(255)
                out.fill_(float("nan"))
                alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert (
                    torch.cuda.memory_stats()["allocation.all.allocated"]
                    == alloc_before
                )
                assert pointers == (source.data_ptr(), out.data_ptr(), ws.data_ptr())
                assert_close(out, (source.float() @ decoded.T) * scale_factor)
            graph.reset()
    torch.testing.assert_close(storage.view(torch.uint8), saved_scales, atol=0, rtol=0)


@pytest.mark.parametrize("logical_k,stored_k", [(136, 256), (240, 256), (576, 640)])
@pytest.mark.parametrize("tile_n", [16, 32, 64])
def test_nvfp4_tc_gemv_padded_k_ignores_poisoned_tail(logical_k, stored_k, tile_n):
    require_b12x()
    torch.manual_seed(9901 + logical_k + tile_n)
    m, n = 13, 256
    source = torch.randn(m, logical_k, device="cuda", dtype=torch.bfloat16)
    codes = torch.randint(0, 256, (n, stored_k // 2), dtype=torch.uint8, device="cuda")
    scales = (torch.rand(n, stored_k // 16, device="cuda") * 2 + 0.125).to(
        torch.float8_e4m3fn
    )
    # Poison scale bytes strictly past logical_k with E4M3 NaN (0x7F) to prove
    # padded weight columns never enter the MMA accumulator.
    poison_start = (logical_k + 15) // 16
    scales_u8 = scales.view(torch.uint8).clone()
    scales_u8[:, poison_start:] = 0x7F
    scales_poisoned = scales_u8.view(torch.float8_e4m3fn)
    gain = torch.tensor([0.0625], dtype=torch.float32, device="cuda")
    weight = replace(
        blockscaled.pack_weight(
            codes,
            swizzle_block_scale(scales_poisoned),
            recipe="nvfp4",
            global_scale=gain,
        ),
        in_features=logical_k,
    )
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32,
        device="cuda",
    )
    decoded = torch.stack(
        (lut[(codes & 15).long()], lut[(codes >> 4).long()]), -1
    ).flatten(-2)
    scale_expanded = scales.float().repeat_interleave(16, dim=1)
    expected = (
        source.float()
        @ (
            (decoded[:, :logical_k] * scale_expanded[:, :logical_k])
            .to(torch.bfloat16)
            .float()
            * gain
        ).T
    )

    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=1,
        mma_warps=4 if tile_n == 64 else 2,
        a16_backend="tc_gemv",
    )
    with prepared_execution(
        source, weight, activation_mode="a16", expected_m=m, config=cfg
    ) as (_, plan):
        actual = blockscaled.mm(source, weight, plan=plan)
        assert torch.isfinite(actual).all()
        assert_close(actual, expected)


@pytest.mark.parametrize("split_k", [1, 2])
@pytest.mark.parametrize("tile_n", [16, 32, 64])
def test_nvfp4_tc_gemv_dynamic_rows_and_strided_source(split_k, tile_n):
    require_b12x()
    torch.manual_seed(5512)
    capacity, n, k = 32, 512, 512
    weight, decoded, _ = make_weight("nvfp4", n, k)
    # Create a non-contiguous 2D source with 8-element aligned row stride.
    backing = torch.randn(capacity, k + 16, device="cuda", dtype=torch.bfloat16)
    source = backing[:, :k]
    assert not source.is_contiguous() and source.stride(0) % 8 == 0
    out = torch.empty(capacity, n, device="cuda", dtype=torch.bfloat16)
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    ws = make_workspace(source, weight, activation_mode="a16", out=out, config=cfg)
    with prepared_execution(
        source, weight, activation_mode="a16", out=out, workspace=ws, config=cfg
    ) as (_, plan):
        with kernel_resolution_guard("nvfp4 tc_gemv dynamic rows"):
            for rows in (1, 7, 8, 9, 16, 17, 28, 32):
                out.fill_(float("nan"))
                ws.fill_(255)
                blockscaled.mm(
                    source[:rows], weight, out=out[:rows], workspace=ws, plan=plan
                )
                assert_close(out[:rows], source[:rows].float() @ decoded.T)
                assert torch.isnan(out[rows:]).all()


def test_nvfp4_tc_gemv_swiglu_bf16():
    require_b12x()
    torch.manual_seed(6603)
    m, n, k = 7, 256, 512
    weight, decoded, _ = make_weight("nvfp4", n, k)
    source = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16)
    gate, up = source.chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate) * up).float() @ decoded.T
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=2,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    ws = make_workspace(
        source,
        weight,
        activation_mode="a16",
        source_activation="swiglu_bf16",
        out=out,
        config=cfg,
    )
    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        source_activation="swiglu_bf16",
        out=out,
        workspace=ws,
        config=cfg,
    ) as (_, plan):
        blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
        assert_close(out, expected)


def _make_mxfp4_weight(
    n: int, k: int, device: str = "cuda", *, logical_k: int | None = None
):
    from .test_blockscaled import _dequantize_mxfp4_rows, _quantize_mxfp4_rows

    source = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.25
    packed, scale_rows = _quantize_mxfp4_rows(source)
    storage = swizzle_block_scale(scale_rows)
    weight = blockscaled.pack_weight(packed, storage, recipe="mxfp4")
    if logical_k is not None and logical_k < k:
        weight = replace(weight, in_features=logical_k)
    decoded = _dequantize_mxfp4_rows(packed, scale_rows)
    if logical_k is not None and logical_k < k:
        decoded = decoded[:, :logical_k]
    return weight, decoded, storage


def test_nvfp4_tc_gemv_dsmem_auto_gating_and_smem_contracts(monkeypatch):
    from types import SimpleNamespace

    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
        NVFP4MultiRowTCGemvKernel,
        _nvfp4_tc_gemv_auto_dsmem,
        nvfp4_tc_gemv_smem_bytes,
    )

    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d=None: 120)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _d=None: True)
    monkeypatch.setattr(dsmem, "get_active_sm_count", lambda _d=None, stream=None: 188)
    monkeypatch.setattr(dsmem, "device_sm_limits", lambda _d=None: (101376, 65536))

    # Single-wave N16 split_k in (2, 4) auto-enables DSMEM on SM120.
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 512, 2, 16, max_rows=8, warps=4, padded_k=2048)
        is True
    )
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 512, 4, 16, max_rows=8, warps=4, padded_k=2048)
        is True
    )
    # Multi-tile N32/N64/N128 and split_k=1/8 do not auto-enable DSMEM.
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 512, 2, 32, max_rows=8, warps=4, padded_k=2048)
        is False
    )
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 1024, 2, 64, max_rows=16, warps=4, padded_k=2048)
        is False
    )
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 512, 1, 16, max_rows=8, warps=4, padded_k=2048)
        is False
    )
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 512, 8, 16, max_rows=8, warps=4, padded_k=2048)
        is False
    )

    # Env kill-switch disables auto DSMEM immediately.
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    assert (
        _nvfp4_tc_gemv_auto_dsmem(0, 512, 2, 16, max_rows=8, warps=4, padded_k=2048)
        is False
    )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)

    # Plan memory requirements drop split-K scratch to 0 under DSMEM for both NVFP4 and MXFP4.
    fake_device = SimpleNamespace(ordinal=0, identity=IDENTITY_SM120)
    for recipe in ("nvfp4", "mxfp4"):
        q = BlockscaledQuery(
            recipe=recipe,
            num_tokens=8,
            in_features=2048,
            padded_in_features=2048,
            out_features=512,
            activation_mode="a16",
            workspace_form="provided",
            global_scale_kind="multiplier" if recipe == "nvfp4" else "none",
        )
        cfg = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=4,
            mma_warps=4,
            a16_backend="tc_gemv",
        )
        plan = blockscaled.plan(q, override=cfg)
        mem_on = plan._memory_requirements(cfg, fake_device)
        assert mem_on.scratch == ()
        monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
        mem_off = plan._memory_requirements(cfg, fake_device)
        assert len(mem_off.scratch) == 1
        assert mem_off.scratch[0].nbytes == nvfp4_tc_gemv_workspace_bytes(8, 512, 4, 16)
        monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)

    # Kernel validation & SMEM sizing contracts.
    k_nv = NVFP4MultiRowTCGemvKernel(
        512,
        2048,
        2048,
        1,
        split_k=4,
        warps=4,
        n_per_cta=16,
        use_dsmem=True,
        recipe="nvfp4",
    )
    k_mx = NVFP4MultiRowTCGemvKernel(
        512,
        2048,
        2048,
        1,
        split_k=4,
        warps=4,
        n_per_cta=16,
        use_dsmem=True,
        recipe="mxfp4",
    )
    assert k_nv.scale_group == 16 and k_nv.k_blocks4 == 32 and k_nv.scale_shift == 1
    assert k_mx.scale_group == 32 and k_mx.k_blocks4 == 16 and k_mx.scale_shift == 2
    assert nvfp4_tc_gemv_smem_bytes(
        8, 16, 2048, 4, 4, use_dsmem=True
    ) == dsmem.dsmem_partials_smem_bytes(4, 8, 1)
    assert (
        nvfp4_tc_gemv_smem_bytes(32, 64, 2048, 2, 4, use_dsmem=True)
        >= 4 * 4 * 32 * 4 * 4 + 16
    )
    with pytest.raises(ValueError, match="DSMEM cluster split-K"):
        NVFP4MultiRowTCGemvKernel(
            512, 2048, 2048, 1, split_k=1, warps=4, n_per_cta=16, use_dsmem=True
        )
    with pytest.raises(ValueError, match="alpha_reciprocal"):
        NVFP4MultiRowTCGemvKernel(
            512,
            2048,
            2048,
            1,
            split_k=1,
            warps=4,
            n_per_cta=16,
            alpha_reciprocal=True,
            recipe="mxfp4",
        )
    with pytest.raises(ValueError, match="recipe"):
        NVFP4MultiRowTCGemvKernel(512, 2048, 2048, 1, recipe="mxfp8")


def test_nvfp4_tc_gemv_dsmem_occupancy_fallback_and_provided_fail_closed(monkeypatch):
    from types import SimpleNamespace

    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_mod

    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d=None: 120)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _d=None: True)
    monkeypatch.setattr(dsmem, "get_active_sm_count", lambda _d=None, stream=None: 188)
    monkeypatch.setattr(dsmem, "device_sm_limits", lambda _d=None: (101376, 65536))
    monkeypatch.setattr(
        nv_mod, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: False
    )

    seen_dsmem: list[bool] = []

    def _fake_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        alpha_reciprocal,
        use_pdl,
        evict_ck128=False,
        pipeline_x=False,
        use_dsmem=False,
        recipe="nvfp4",
    ):
        seen_dsmem.append(bool(use_dsmem))
        fn = lambda *_a, **_kw: None
        fn.use_dsmem = bool(use_dsmem)
        fn.recipe = recipe
        return fn

    monkeypatch.setattr(nv_mod, "_compile_nvfp4_tc_gemv_cached", _fake_cached)

    # Direct auto compile falls back cleanly from True -> False when live occupancy rejects cluster.
    launcher = nv_mod.compile_nvfp4_tc_gemv(
        0, 512, 2048, 2048, 8, 4, 4, 16, use_pdl=False
    )
    assert seen_dsmem == [True, False]
    assert launcher.use_dsmem is False

    # Explicit use_dsmem=True raises RuntimeError when occupancy rejects cluster.
    with pytest.raises(RuntimeError, match="cannot launch cluster_size=4"):
        nv_mod.compile_nvfp4_tc_gemv(
            0, 512, 2048, 2048, 8, 4, 4, 16, use_pdl=False, use_dsmem=True
        )

    # Provided-workspace Plan._materialize fails closed if planning budgeted 0 split-K scratch
    # for DSMEM but live occupancy fell back to a non-DSMEM launcher.
    monkeypatch.setattr(_preparation, "load_programs", lambda _p: None)
    monkeypatch.setattr(
        _preparation, "compile_packed", lambda *_a, **_kw: {"gemm": launcher}
    )
    fake_device = SimpleNamespace(ordinal=0, identity=IDENTITY_SM120)
    for recipe in ("nvfp4", "mxfp4"):
        q = BlockscaledQuery(
            recipe=recipe,
            num_tokens=8,
            in_features=2048,
            padded_in_features=2048,
            out_features=512,
            activation_mode="a16",
            workspace_form="provided",
            global_scale_kind="multiplier" if recipe == "nvfp4" else "none",
        )
        cfg = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=4,
            mma_warps=4,
            a16_backend="tc_gemv",
        )
        plan = blockscaled.plan(q, override=cfg)
        assert plan._memory_requirements(cfg, fake_device).scratch == ()
        with pytest.raises(RuntimeError, match="failed live occupancy validation"):
            plan._materialize(SimpleNamespace(config=cfg), fake_device)

        # Env flip between memory() (budgeted 0 scratch) and materialize() still fails closed.
        plan_flip = blockscaled.plan(q, override=cfg)
        assert plan_flip._memory_requirements(cfg, fake_device).scratch == ()
        monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
        try:
            with pytest.raises(RuntimeError, match="failed live occupancy validation"):
                plan_flip._materialize(SimpleNamespace(config=cfg), fake_device)
        finally:
            monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)

        # Explicitly undersized caller workspace fails closed; sufficiently funded workspace succeeds.
        needed_ws = _preparation._workspace_bytes(q, cfg, IDENTITY_SM120)
        q_small = replace(q, workspace_nbytes=max(needed_ws - 1, 0))
        plan_small = blockscaled.plan(q_small, override=cfg)
        assert plan_small._memory_requirements(cfg, fake_device).scratch == ()
        with pytest.raises(RuntimeError, match="failed live occupancy validation"):
            plan_small._materialize(SimpleNamespace(config=cfg), fake_device)

        q_large = replace(q, workspace_nbytes=needed_ws)
        plan_large = blockscaled.plan(q_large, override=cfg)
        assert plan_large._memory_requirements(cfg, fake_device).scratch == ()
        state = plan_large._materialize(SimpleNamespace(config=cfg), fake_device)
        assert state.required_workspace == needed_ws


def test_nvfp4_tc_gemv_n128_upgrade_threshold_by_sm_count(monkeypatch):
    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_mod

    seen_n_per_cta: list[int] = []

    def _fake_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        alpha_reciprocal,
        use_pdl,
        evict_ck128=False,
        pipeline_x=False,
        use_dsmem=False,
        recipe="nvfp4",
    ):
        seen_n_per_cta.append(int(n_per_cta))
        fn = lambda *_a, **_kw: None
        fn.n_per_cta = int(n_per_cta)
        return fn

    monkeypatch.setattr(nv_mod, "_compile_nvfp4_tc_gemv_cached", _fake_cached)

    # <= 64 SMs (e.g. SM121 GB10, 48 SMs): upgrades at >= 72 CTAs, stays 64 below 72.
    with monkeypatch.context() as mp:
        mp.setattr(dsmem, "get_active_sm_count", lambda _d=None, stream=None: 48)
        assert (
            nv_mod.compile_nvfp4_tc_gemv(
                0, 9216, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
            ).n_per_cta
            == 128
        )
        assert (
            nv_mod.compile_nvfp4_tc_gemv(
                0, 8192, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
            ).n_per_cta
            == 64
        )

    # > 64 SMs (e.g. SM120, 188 SMs): requires >= 128 CTAs.
    with monkeypatch.context() as mp:
        mp.setattr(dsmem, "get_active_sm_count", lambda _d=None, stream=None: 188)
        assert (
            nv_mod.compile_nvfp4_tc_gemv(
                0, 9216, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
            ).n_per_cta
            == 64
        )
        assert (
            nv_mod.compile_nvfp4_tc_gemv(
                0, 16384, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
            ).n_per_cta
            == 128
        )

    # Unavailable CUDA (CPU-only torch raising AssertionError) does not raise
    # and keeps the conservative 128-CTA floor.
    def _raise_no_cuda(_d=None):
        raise AssertionError("Torch not compiled with CUDA enabled")

    with monkeypatch.context() as mp:
        mp.setattr(dsmem, "_stream_green_ctx_sm_count", lambda *_a, **_kw: None)
        mp.setattr(dsmem.torch.cuda, "get_device_properties", _raise_no_cuda)
        assert (
            nv_mod.compile_nvfp4_tc_gemv(
                0, 9216, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
            ).n_per_cta
            == 64
        )
        assert (
            nv_mod.compile_nvfp4_tc_gemv(
                0, 16384, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
            ).n_per_cta
            == 128
        )
    assert seen_n_per_cta == [128, 64, 64, 128, 64, 128]


@pytest.mark.parametrize("identity", [IDENTITY_SM120, IDENTITY_SM121])
def test_mxfp4_tc_gemv_tuning_contracts_and_defaults(identity):
    # Explicit activation_mode="a16" is eligible and defaults to tc_gemv for M <= 80.
    for m in (1, 7, 8, 16, 32, 64, 80):
        q = BlockscaledQuery(
            recipe="mxfp4",
            num_tokens=m,
            in_features=5120,
            padded_in_features=5120,
            out_features=4096,
            activation_mode="a16",
            global_scale_kind="none",
        )
        assert nvfp4_a16_tc_gemv_eligible(q, identity)
        TUNING.validate_query(q, identity)
        cfg = TUNING.default_config(q, identity)
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        TUNING.validate_config(q, cfg, identity)
        choices = [c for _, c in TUNING.choices(q, identity)]
        assert choices and all(
            c.mode == "a16" and c.a16_backend == "tc_gemv" for c in choices
        )

    # activation_mode="auto" keeps quantized default (backward-compat) while racing A16 + quantized.
    q_auto = BlockscaledQuery(
        recipe="mxfp4",
        num_tokens=8,
        in_features=2560,
        padded_in_features=2560,
        out_features=512,
        activation_mode="auto",
        global_scale_kind="none",
    )
    assert TUNING.default_config(q_auto, identity).mode == "quantized"
    auto_choices = [c for _, c in TUNING.choices(q_auto, identity)]
    assert any(c.mode == "quantized" for c in auto_choices)
    assert any(c.mode == "a16" and c.a16_backend == "tc_gemv" for c in auto_choices)
    assert not any(c.mode == "a16" and c.a16_backend == "auto" for c in auto_choices)
    for c in auto_choices:
        TUNING.validate_config(q_auto, c, identity)

    # Non-K256-aligned K=128 with activation_mode="auto" routes cleanly to A16 tc_gemv.
    q_k128 = BlockscaledQuery(
        recipe="mxfp4",
        num_tokens=4,
        in_features=128,
        padded_in_features=128,
        out_features=256,
        activation_mode="auto",
        global_scale_kind="none",
    )
    assert TUNING.default_config(q_k128, identity).a16_backend == "tc_gemv"
    k128_choices = [c for _, c in TUNING.choices(q_k128, identity)]
    assert k128_choices and all(
        c.mode == "a16" and c.a16_backend == "tc_gemv" for c in k128_choices
    )

    # K % 256 == 0 where quantized is ineligible (row-strided source or tight workspace_nbytes=0)
    # must default and enumerate only valid A16 tc_gemv configs without raising ValueError.
    for q_inelig in (
        BlockscaledQuery(
            recipe="mxfp4",
            num_tokens=8,
            in_features=256,
            padded_in_features=256,
            out_features=512,
            activation_mode="auto",
            source_contiguous=False,
            source_aligned=True,
            global_scale_kind="none",
        ),
        BlockscaledQuery(
            recipe="mxfp4",
            num_tokens=8,
            in_features=256,
            padded_in_features=256,
            out_features=512,
            activation_mode="auto",
            workspace_form="provided",
            workspace_nbytes=0,
            global_scale_kind="none",
        ),
    ):
        TUNING.validate_query(q_inelig, identity)
        cfg_inelig = TUNING.default_config(q_inelig, identity)
        assert cfg_inelig.mode == "a16" and cfg_inelig.a16_backend == "tc_gemv"
        TUNING.validate_config(q_inelig, cfg_inelig, identity)
        inelig_choices = [c for _, c in TUNING.choices(q_inelig, identity)]
        assert inelig_choices and all(
            c.mode == "a16" and c.a16_backend == "tc_gemv" for c in inelig_choices
        )
        for c in inelig_choices:
            TUNING.validate_config(q_inelig, c, identity)

    # Rejects TMA A16, ineligible A16 shapes, and activation global scale.
    with pytest.raises(ValueError, match="tc_gemv"):
        TUNING.validate_config(
            q_auto,
            BlockscaledConfig(mode="a16", tile_m=16, tile_n=64, tile_k=128, split_k=1),
            identity,
        )
    with pytest.raises(ValueError, match="MXFP4 A16"):
        TUNING.validate_query(
            BlockscaledQuery(
                recipe="mxfp4",
                num_tokens=81,
                in_features=2560,
                padded_in_features=2560,
                out_features=4096,
                activation_mode="a16",
                global_scale_kind="none",
            ),
            identity,
        )
    with pytest.raises(ValueError, match="global scale"):
        TUNING.validate_query(
            replace(q_auto, activation_scale_available=True),
            identity,
        )


@pytest.mark.parametrize("m", [1, 7, 16, 32])
@pytest.mark.parametrize("tile_n", [16, 32, 64])
@pytest.mark.parametrize("split_k", [2, 4])
def test_nvfp4_tc_gemv_dsmem_cluster_splitk_parity_and_graph_replay(m, tile_n, split_k):
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
        compile_nvfp4_tc_gemv,
        nvfp4_tc_gemv_flags_bytes,
    )

    device = require_b12x()
    ordinal = torch.cuda.current_device()
    torch.manual_seed(8100 + m * 17 + tile_n * 3 + split_k)
    n, k = 384, 1024
    weight, decoded, scale_bytes = make_weight("nvfp4", n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    fp32_ref = source.float() @ decoded.T

    fn_l2 = compile_nvfp4_tc_gemv(
        ordinal, n, k, k, m, split_k, 4, tile_n, use_pdl=False, use_dsmem=False
    )
    fn_dsmem = compile_nvfp4_tc_gemv(
        ordinal, n, k, k, m, split_k, 4, tile_n, use_pdl=False, use_dsmem=True
    )
    fn_dsmem_pdl = compile_nvfp4_tc_gemv(
        ordinal, n, k, k, m, split_k, 4, tile_n, use_pdl=True, use_dsmem=True
    )
    assert fn_l2.use_dsmem is False
    assert fn_dsmem.use_dsmem is True
    assert fn_dsmem_pdl.use_dsmem is True

    out_l2 = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    out_dsmem = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    out_pdl = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ws = torch.empty(
        nvfp4_tc_gemv_workspace_bytes(m, n, split_k, tile_n),
        device=device,
        dtype=torch.uint8,
    )
    flags = torch.zeros(
        nvfp4_tc_gemv_flags_bytes(n, split_k, tile_n) // 4,
        device=device,
        dtype=torch.uint32,
    )
    stream = torch.cuda.current_stream().cuda_stream
    fn_l2(
        source,
        weight.values,
        scale_bytes,
        weight.global_scale,
        out_l2,
        ws,
        flags,
        stream,
    )
    # DSMEM runs with scratch=None and flags=None.
    fn_dsmem(
        source,
        weight.values,
        scale_bytes,
        weight.global_scale,
        out_dsmem,
        None,
        None,
        stream,
    )
    fn_dsmem_pdl(
        source,
        weight.values,
        scale_bytes,
        weight.global_scale,
        out_pdl,
        None,
        None,
        stream,
    )
    torch.cuda.synchronize()
    _assert_bf16_parity(out_dsmem, out_l2, fp32_ref)
    torch.testing.assert_close(out_pdl, out_dsmem, atol=0, rtol=0)

    # CUDA-graph capture and replay with zero allocations.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_stream = torch.cuda.current_stream().cuda_stream
        fn_dsmem(
            source,
            weight.values,
            scale_bytes,
            weight.global_scale,
            out_dsmem,
            None,
            None,
            capture_stream,
        )
    for sign in (-1.0, 0.5):
        source.mul_(sign)
        fp32_ref = fp32_ref * sign
        out_dsmem.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
        assert_close(out_dsmem, fp32_ref)
    graph.reset()


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32])
@pytest.mark.parametrize("tile_n", [16, 32, 64])
@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_mxfp4_tc_gemv_a16_parity_splits_and_dsmem(m, tile_n, split_k):
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import compile_nvfp4_tc_gemv

    device = require_b12x()
    ordinal = torch.cuda.current_device()
    torch.manual_seed(9100 + m * 29 + tile_n * 5 + split_k)
    n, k = 384, 1024
    weight, decoded, scale_bytes = _make_mxfp4_weight(n, k, device=device)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    fp32_ref = source.float() @ decoded.T

    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ws = make_workspace(source, weight, activation_mode="a16", out=out, config=cfg)
    ws.fill_(255)
    with prepared_execution(
        source, weight, activation_mode="a16", out=out, workspace=ws, config=cfg
    ) as (_, plan):
        actual = blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
        assert_close(actual, fp32_ref)

    if split_k in (2, 4):
        fn_dsmem = compile_nvfp4_tc_gemv(
            ordinal, n, k, k, m, split_k, 4, tile_n, use_dsmem=True, recipe="mxfp4"
        )
        out_dsmem = torch.full(
            (m, n), float("nan"), device=device, dtype=torch.bfloat16
        )
        stream = torch.cuda.current_stream().cuda_stream
        fn_dsmem(
            source, weight.values, scale_bytes, None, out_dsmem, None, None, stream
        )
        torch.cuda.synchronize()
        assert_close(out_dsmem, fp32_ref)


def test_mxfp4_tc_gemv_chunk_k_coverage_contract():
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import effective_nvfp4_tc_gemv_chunk_k

    observed = {
        effective_nvfp4_tc_gemv_chunk_k(
            padded_k=k, split_k=1, mma_warps=4, n_per_cta=tile_n
        )
        for k in (64, 128, 256, 512, 2048)
        for tile_n in (16, 64)
    }
    assert observed == {64, 128, 256}


@pytest.mark.parametrize("k", [64, 128, 256, 512, 2048])
@pytest.mark.parametrize("tile_n", [16, 64])
def test_mxfp4_tc_gemv_all_chunk_k_and_padded_tail(k, tile_n):
    device = require_b12x()
    torch.manual_seed(9400 + k + tile_n)
    m, n = 7, 256
    logical_k = k - 16 if k >= 256 else k
    weight, decoded, _ = _make_mxfp4_weight(n, k, device=device, logical_k=logical_k)
    source = torch.randn(m, logical_k, device=device, dtype=torch.bfloat16) * 0.25
    fp32_ref = source.float() @ decoded.T
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=1,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    out = torch.empty(m, n, device=device, dtype=torch.bfloat16)
    with prepared_execution(
        source, weight, activation_mode="a16", out=out, config=cfg
    ) as (_, plan):
        blockscaled.mm(source, weight, out=out, plan=plan)
        assert_close(out, fp32_ref)


@pytest.mark.parametrize(
    "recipe,m,n,k,split_k,warps,tile_n,use_pdl,pipeline_x",
    [
        ("nvfp4", 16, 256, 2048, 2, 4, 64, False, True),
        ("nvfp4", 4, 256, 2048, 2, 8, 128, False, False),
        ("mxfp4", 4, 256, 2048, 4, 4, 16, True, False),
    ],
)
def test_tc_gemv_dsmem_extended_paths(
    recipe, m, n, k, split_k, warps, tile_n, use_pdl, pipeline_x
):
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import compile_nvfp4_tc_gemv

    device = require_b12x()
    torch.manual_seed(9700 + m + tile_n + int(use_pdl) + int(pipeline_x))
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    if recipe == "nvfp4":
        weight, decoded, scale_bytes = make_weight("nvfp4", n, k)
        gscale = weight.global_scale
    else:
        weight, decoded, scale_bytes = _make_mxfp4_weight(n, k, device=device)
        gscale = None
    fp32_ref = source.float() @ decoded.T
    out = torch.empty(m, n, device=device, dtype=torch.bfloat16)
    fn = compile_nvfp4_tc_gemv(
        torch.cuda.current_device(),
        n,
        k,
        k,
        m,
        split_k,
        warps,
        tile_n,
        use_pdl=use_pdl,
        pipeline_x=pipeline_x,
        use_dsmem=True,
        recipe=recipe,
    )
    assert getattr(fn, "use_dsmem", False) is True
    fn(
        source,
        weight.values,
        scale_bytes,
        gscale,
        out,
        None,
        None,
        torch.cuda.current_stream(device).cuda_stream,
    )
    torch.cuda.synchronize(device)
    assert_close(out, fp32_ref)


@pytest.mark.parametrize("tile_n", [16, 64])
def test_nvfp4_tc_gemv_16byte_aligned_weight_fallback(tile_n):
    """Verify 256-bit evict-first loads fall back cleanly to 2x128-bit when values is 16B aligned."""
    require_b12x()
    torch.manual_seed(8813 + tile_n)
    m, n, k = 24, 256, 1024
    weight, decoded, _ = make_weight("nvfp4", n, k)
    raw_bytes = weight.values.numel()
    storage = torch.empty(raw_bytes + 32, device="cuda", dtype=torch.uint8)
    offset = 16 if (storage.data_ptr() % 32 == 0) else 0
    shifted = storage[offset : offset + raw_bytes].view(n, k // 2)
    assert shifted.data_ptr() % 32 == 16
    shifted.copy_(weight.values)
    shifted_weight = blockscaled.pack_weight(
        shifted,
        weight.scale_mma,
        recipe="nvfp4",
        global_scale=weight.global_scale,
        global_scale_kind=weight.global_scale_kind,
    )
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
    expected = source.float() @ decoded.T
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=1,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    with prepared_execution(
        source, shifted_weight, activation_mode="a16", expected_m=m, config=cfg
    ) as (_, plan):
        actual = blockscaled.mm(source, shifted_weight, plan=plan)
        assert_close(actual, expected)


@pytest.mark.parametrize(
    "m,n,k,tile_n,split_k,warps",
    [
        (8, 256, 5376, 16, 8, 4),
        (4, 256, 4096, 16, 1, 16),
    ],
)
def test_nvfp4_tc_gemv_strided_k256_parity(m, n, k, tile_n, split_k, warps):
    """Verify strided K=256 supports uneven split-K on K%256==0 and 16-warp tile_n=16."""
    require_b12x()
    torch.manual_seed(8900 + m + k + split_k + warps)
    weight, decoded, _ = make_weight("nvfp4", n, k)
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
    expected = source.float() @ decoded.T
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=warps,
        a16_backend="tc_gemv",
    )
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    ws = make_workspace(source, weight, activation_mode="a16", out=out, config=cfg)
    with prepared_execution(
        source, weight, activation_mode="a16", out=out, workspace=ws, config=cfg
    ) as (_, plan):
        blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
        assert_close(out, expected)
