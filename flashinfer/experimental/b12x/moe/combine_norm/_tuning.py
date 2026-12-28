# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Geometry and mode contract for prepared SM120 fused MoE combine + residual + RMSNorm."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import make_fixed_contract


@dataclass(frozen=True, kw_only=True)
class FusedMoeCombineNormQuery:
    hidden_size: int
    top_k: int
    has_shared_expert: bool = False
    has_residual: bool = False
    norm_dtype: str | None = "fp32"
    norm_weight_dtype: str = "bfloat16"
    use_pdl: bool = True
    fast_math: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_size, bool)
            or not isinstance(self.hidden_size, int)
            or not 0 < self.hidden_size <= 16384
        ):
            raise ValueError("hidden_size must be an int in 1..16384")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or not 2 <= self.top_k <= 16
        ):
            raise ValueError("top_k must be an int in 2..16")
        if self.norm_dtype not in (None, "fp32", "fp64"):
            raise ValueError("norm_dtype must be None, 'fp32', or 'fp64'")
        if self.norm_weight_dtype not in ("bfloat16", "float32"):
            raise ValueError("norm_weight_dtype must be 'bfloat16' or 'float32'")
        if self.norm_dtype is None and self.norm_weight_dtype != "bfloat16":
            raise ValueError(
                "norm_weight_dtype must be 'bfloat16' when norm_dtype is None"
            )
        for name in ("has_shared_expert", "has_residual", "use_pdl", "fast_math"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")


TUNING = make_fixed_contract(
    component_id="moe.combine_norm",
    query_type=FusedMoeCombineNormQuery,
    backend="cute",
)
