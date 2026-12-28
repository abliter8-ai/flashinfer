"""SM121 (GB10) default-config contracts and GPU replay parity for BLOCK_CODECS."""

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._tuning import (
    BlockscaledConfig,
    BlockscaledQuery,
    TUNING,
    _sm121_block_codec_default_config,
)
from b12x.preparation import DeviceIdentity
from b12x.preparation.device import detect_device
from b12x.testing.iq2_xs_reference import dequantize_blocks
from ._blockscaled import prepared
from ..conftest import require_b12x
from .test_iq2_xs import assert_gemm_close, blocks


SM121 = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")
SM103 = DeviceIdentity("nvidia", (10, 3), 160, "SM103")


def _query(recipe, m, n, k, **kwargs):
    return BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        **kwargs,
    )


def _hashable(value):
    if hasattr(value, "items"):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    return value


@pytest.mark.parametrize(
    "recipe,m,n,k,expected",
    [
        # Q8_0 wide (N >= 4096, K >= 1536); M <= 32 defaults to Q8_0MultiRowTCGemv.
        ("q8_0", 1, 4096, 1536, (16, 16, 32, 1, 16, "tc_gemv")),
        ("q8_0", 8, 6144, 4096, (16, 16, 32, 1, 16, "tc_gemv")),
        ("q8_0", 32, 151936, 4096, (16, 16, 32, 1, 8, "tc_gemv")),
        ("q8_0", 33, 4096, 1536, (16, 64, 64, 1)),
        ("q8_0", 64, 12288, 4096, (16, 64, 64, 1)),
        ("q8_0", 65, 4096, 4096, (32, 64, 64, 1)),
        ("q8_0", 96, 151936, 4096, (32, 64, 64, 1)),
        # Q8_0 narrow (1024 <= N < 4096, K >= 1024)
        ("q8_0", 1, 1024, 1024, (16, 16, 32, 1, 16, "tc_gemv")),
        ("q8_0", 31, 2048, 4096, (16, 16, 32, 1, 8, "tc_gemv")),
        ("q8_0", 32, 1024, 4096, (16, 16, 32, 1, 8, "tc_gemv")),
        ("q8_0", 64, 2048, 4096, (32, 64, 64, 1)),
        ("q8_0", 80, 2048, 4096, (32, 64, 64, 1)),
        ("q8_0", 64, 3072, 4096, (32, 64, 64, 1)),
        ("q8_0", 65, 3072, 4096, (64, 64, 64, 1)),
        ("q8_0", 96, 3072, 4096, (64, 64, 64, 1)),
        # IQ2_XS / IQ2_XXS wide (N >= 128 * 48 = 6144)
        ("iq2_xs", 1, 6144, 4096, (8, 64, 256, 1)),
        ("iq2_xs", 8, 12288, 4096, (8, 64, 256, 1)),
        ("iq2_xs", 9, 6144, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 16, 12288, 4096, (16, 64, 256, 1)),
        ("iq2_xxs", 2, 6144, 1024, (8, 64, 256, 1)),
        ("iq2_xxs", 16, 6144, 4096, (16, 64, 256, 1)),
        # IQ2_XS / IQ2_XXS narrow/mid (1024 <= N < 6144)
        ("iq2_xs", 1, 1024, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 16, 2048, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 16, 4096, 1024, (16, 64, 256, 1)),
        ("iq2_xs", 16, 4096, 2048, (16, 128, 256, 1)),
        ("iq2_xs", 16, 5120, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 24, 1024, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 32, 1536, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 24, 2048, 4096, (16, 128, 256, 1)),
        ("iq2_xs", 32, 4096, 4096, (16, 64, 256, 1)),
        ("iq2_xs", 48, 1024, 4096, (16, 128, 256, 1)),
        ("iq2_xxs", 16, 4096, 4096, (16, 128, 256, 1)),
        ("iq2_xxs", 32, 2048, 4096, (16, 128, 256, 1)),
        ("iq2_xxs", 64, 1024, 4096, (16, 128, 256, 1)),
    ],
)
@pytest.mark.parametrize("workspace_nbytes", [None, 0])
def test_sm121_block_codec_defaults_and_reachability(
    recipe, m, n, k, expected, workspace_nbytes
):
    q = _query(recipe, m, n, k, workspace_nbytes=workspace_nbytes)
    extra = {}
    if len(expected) > 4:
        extra["mma_warps"] = expected[4]
        extra["a16_backend"] = expected[5]
    expected_cfg = BlockscaledConfig(
        mode="a16",
        tile_m=expected[0],
        tile_n=expected[1],
        tile_k=expected[2],
        split_k=expected[3],
        **extra,
    )
    default = TUNING.default_config(q, SM121)
    assert default == expected_cfg
    TUNING.validate_config(q, default, SM121)

    off_q = replace(q, autotune_effort="off")
    off_plan = TUNING.eligible_plan(off_q, SM121)
    assert off_plan.legal_count == 1
    assert tuple(cfg for _, cfg in TUNING.choices(off_q, SM121)) == (default,)

    key = _hashable(TUNING.equivalence_key(q, SM121, default))
    for level in ("default", "audit"):
        level_q = replace(q, autotune_effort=level)
        keys = {
            _hashable(TUNING.equivalence_key(level_q, SM121, cfg))
            for _, cfg in TUNING.choices(level_q, SM121)
        }
        assert key in keys


@pytest.mark.parametrize("recipe", ("q8_0", "iq2_xs", "iq2_xxs"))
@pytest.mark.parametrize("n", (1024, 1536, 2048, 3072, 4096, 5120, 6144))
def test_sm121_block_codec_every_integer_row_satisfies_default_effort(recipe, n):
    """Every integer M in 1..96 stays legal and passes default-effort predicates."""
    boundary_rows = {1, 2, 3, 8, 9, 16, 17, 24, 31, 32, 33, 48, 64, 65, 80, 96}
    for m in range(1, 97):
        q = _query(recipe, m, n, 4096, autotune_effort="default")
        default = TUNING.default_config(q, SM121)
        TUNING.validate_config(q, default, SM121)
        TUNING.parameter_space(q, SM121).validate(TUNING.encode_config(default))
        if m in boundary_rows:
            key = _hashable(TUNING.equivalence_key(q, SM121, default))
            keys = {
                _hashable(TUNING.equivalence_key(q, SM121, cfg))
                for _, cfg in TUNING.choices(q, SM121)
            }
            assert key in keys, (
                f"{recipe} M={m} N={n} default={default} missing from choices"
            )


@pytest.mark.parametrize(
    "recipe,m,n,k",
    [
        # Unaligned N (must preserve SIMT / baseline)
        ("q8_0", 4, 576, 4096),
        ("q8_0", 16, 2112, 4096),
        ("iq2_xs", 4, 2112, 4096),
        # Narrow N < 1024 and short K < 1024
        ("q8_0", 16, 512, 4096),
        ("q8_0", 16, 4096, 512),
        ("q8_0", 16, 4096, 1024),
        ("iq2_xs", 16, 512, 4096),
        ("iq2_xs", 16, 4096, 768),
        # Row counts beyond SM121 override bounds
        ("q8_0", 97, 4096, 4096),
        ("q8_0", 128, 12288, 4096),
        ("q8_0", 256, 4096, 4096),
        ("iq2_xs", 17, 6144, 4096),
        ("iq2_xs", 24, 3072, 4096),
        ("iq2_xs", 24, 5120, 4096),
        ("iq2_xs", 48, 2048, 4096),
        ("iq2_xs", 65, 1024, 4096),
        ("iq2_xxs", 65, 4096, 4096),
    ],
)
def test_sm121_block_codec_out_of_scope_boundaries_fall_back(recipe, m, n, k):
    q = _query(recipe, m, n, k)
    assert _sm121_block_codec_default_config(q, SM121) is None
    default = TUNING.default_config(q, SM121)
    TUNING.validate_config(q, default, SM121)


@pytest.mark.parametrize("device", [SM120, SM103, None])
@pytest.mark.parametrize("recipe", ("q8_0", "iq2_xs", "iq2_xxs"))
def test_non_sm121_devices_never_use_sm121_block_codec_override(device, recipe):
    for m in (1, 16, 32, 64, 96):
        for n in (1024, 2048, 4096, 6144):
            q = _query(recipe, m, n, 4096)
            assert _sm121_block_codec_default_config(q, device) is None


@pytest.mark.parametrize("recipe", ("nvfp4", "mxfp8", "mxfp4"))
def test_non_block_codec_recipes_never_use_sm121_block_codec_override(recipe):
    q = _query(recipe, 16, 4096, 4096)
    assert _sm121_block_codec_default_config(q, SM121) is None


@pytest.mark.parametrize(
    "recipe,m,n,k,expected",
    [
        ("q8_0", 16, 4096, 2048, (16, 16, 32, 1, 16, "tc_gemv")),
        ("q8_0", 48, 4096, 2048, (16, 64, 64, 1)),
        ("q8_0", 80, 4096, 2048, (32, 64, 64, 1)),
        ("q8_0", 16, 2048, 2048, (16, 16, 32, 1, 16, "tc_gemv")),
        ("q8_0", 48, 2048, 2048, (32, 64, 64, 1)),
        ("q8_0", 80, 3072, 2048, (64, 64, 64, 1)),
        ("iq2_xs", 2, 6144, 1024, (8, 64, 256, 1)),
        ("iq2_xs", 16, 6144, 1024, (16, 64, 256, 1)),
        ("iq2_xs", 16, 4096, 2048, (16, 128, 256, 1)),
        ("iq2_xs", 24, 4096, 2048, (16, 64, 256, 1)),
        ("iq2_xs", 16, 1024, 1024, (16, 64, 256, 1)),
        ("iq2_xs", 48, 1024, 1024, (16, 128, 256, 1)),
        ("iq2_xxs", 2, 6144, 1024, (8, 64, 256, 1)),
        ("iq2_xxs", 16, 6144, 1024, (16, 64, 256, 1)),
        ("iq2_xxs", 16, 2048, 1024, (16, 64, 256, 1)),
        ("iq2_xxs", 24, 2048, 1024, (16, 128, 256, 1)),
        ("iq2_xxs", 16, 4096, 2048, (16, 128, 256, 1)),
    ],
)
def test_sm121_block_codec_default_graph_replay_parity(recipe, m, n, k, expected):
    device = require_b12x()
    if detect_device(device).identity.compute_capability != (12, 1):
        pytest.skip("requires SM121")

    extra = {}
    if len(expected) > 4:
        extra["mma_warps"] = expected[4]
        extra["a16_backend"] = expected[5]
    expected_cfg = BlockscaledConfig(
        mode="a16",
        tile_m=expected[0],
        tile_n=expected[1],
        tile_k=expected[2],
        split_k=expected[3],
        **extra,
    )

    raw = blocks(n, k, recipe)
    weight = blockscaled.pack_weight(raw.to(device), recipe=recipe)
    # Q8_0MultiRowTCGemv (tc_gemv) multiplies unscaled int8 weights in MMA and applies
    # the FP16 block scale in FP32, whereas the A16 GEMM kernel dequantizes scaled
    # weights to BF16 before MMA.
    reference = (
        dequantize_blocks(raw).float()
        if expected_cfg.a16_backend == "tc_gemv"
        else dequantize_blocks(raw).bfloat16()
    ).to(device)
    source = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    with prepared(source, weight, out=out) as plan:
        assert plan.selection.config == expected_cfg
        with kernel_resolution_guard("SM121 BLOCK_CODECS replay"):
            blockscaled.mm(source, weight, out=out, plan=plan)
            expected_out = (source.float() @ reference.float().T).bfloat16()
            assert_gemm_close(out, expected_out)

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    blockscaled.mm(source, weight, out=out, plan=plan)
                source.neg_()
                out.fill_(float("nan"))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert_gemm_close(out, (-expected_out.float()).bfloat16())
            finally:
                graph.reset()
