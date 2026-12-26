"""CPU planning tests for ungated clamped_relu2 MXFP4 W4A8 CSF scale compression."""

import pytest
import torch

from b12x.moe import fused_moe as moe


@pytest.mark.parametrize("intermediate_size", [2560, 2816, 3584])
def test_plan_weights_accepts_clamped_relu2_mxfp4_csf_aligned(
    intermediate_size: int,
) -> None:
    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=16.0,
        ),
        geometry=moe.MoEGeometry(
            num_experts=512,
            hidden_size=1536,
            intermediate_size=intermediate_size,
        ),
        constraints=moe.WeightPlanConstraints(scale_compression="csf"),
    )
    assert plan.scale_compression == "csf"


@pytest.mark.parametrize("intermediate_size", [2496, 2624, 3008])
def test_plan_weights_rejects_clamped_relu2_mxfp4_csf_unaligned(
    intermediate_size: int,
) -> None:
    with pytest.raises(ValueError, match="128-aligned"):
        moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a8",
                nonlinearity="clamped_relu2",
                io_dtype=torch.bfloat16,
                relu2_clamp_scale=16.0,
            ),
            geometry=moe.MoEGeometry(
                num_experts=512,
                hidden_size=1536,
                intermediate_size=intermediate_size,
            ),
            constraints=moe.WeightPlanConstraints(scale_compression="csf"),
        )
