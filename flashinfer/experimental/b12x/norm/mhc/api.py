"""Public surface for norm.mhc (docs in the op ``__init__``)."""

from __future__ import annotations

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared
from ..._lib.gating import default_is_supported
from ._impl import (
    MHC_DEFAULT_BLOCK_H as DEFAULT_BLOCK_H,
)
from ._tuning import MhcConfig, MhcQuery
from ._impl import (
    MHC_DEFAULT_BLOCK_K as DEFAULT_BLOCK_K,
)
from ._impl import (
    MHC_DEFAULT_SPLIT_K as DEFAULT_SPLIT_K,
)
from ._impl import (
    MHC_MIXES as MIXES,
)
from ._impl import (
    MHC_MULT as MULT,
)
from ._impl import (
    MHC_PARTIALS as PARTIALS,
)
from ._impl import (
    B12XMHCBinding as Binding,
)
from ._impl import (
    B12XMHCScratchCaps as Caps,
)
from ._preparation import plan_mhc as plan
from ._impl import run_collapse
from ._impl import (
    b12x_mhc_post as run_post,
)
from ._impl import (
    b12x_mhc_post_pre as run_post_pre,
)
from ._impl import (
    b12x_mhc_pre as run_pre,
)
from ._impl import (
    _b12x_mhc_post_impl,
    _b12x_mhc_post_pre_impl,
    _b12x_mhc_pre_impl,
    supports_fused_finalize_mxfp8,
    supports_inplace_post_pre,
)
from ._ops import (
    _bound as bound_op,
    _bound_mxfp8 as bound_mxfp8_op,
    post as post_op,
    post_pre_inplace,
    post_pre_lagged_inplace,
    post_pre_lagged_inplace_mxfp8,
)
from ._fused_ar_nonlagged import (
    NONLAGGED_AR_MHC_MAX_TOKENS,
    NONLAGGED_AR_MHC_PARTIAL_COLS,
    compile_nonlagged_allreduce_mhc,
    nonlagged_ar_mhc_partials_shape,
    nonlagged_ar_mhc_tile_and_splits,
    supports_nonlagged_allreduce_mhc,
)
from ._split_lagged import (
    CLUSTER_AR_MHC_MAX_TOKENS,
    MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE,
    MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18,
    SPLIT_LAGGED_FUSED_MAX_TOKENS,
    SPLIT_LAGGED_MAX_TOKENS,
    ReadOnlyFnFusedM18,
    cluster_allreduce_cluster_size,
    cluster_allreduce_transport,
    compile_cluster_allreduce_post_y_norm,
    compile_cluster_post_y_norm,
    compile_readonly_fn_sinkhorn,
    mhc_posty_early_pdl_enabled,
    mhc_ro_k_steps,
    oneshot_channel_sentinel_params,
    readonly_fn_fused_m18_grid_ctas,
    split_lagged_cluster_size,
    split_lagged_partials_shape,
    supports_cluster_allreduce_post_y_norm,
    supports_split_lagged,
)
from ._combine_norm_prep import (
    FusedMhcCombineNormMxfp8Caps,
    FusedMhcCombineNormMxfp8Query,
    plan_combine_norm_mxfp8,
    run_combine_norm_mxfp8,
)
from ._fused_mhc_combine_norm_mxfp8 import (
    FusedMhcCombineNormMxfp8Kernel,
    clear_fused_mhc_combine_norm_mxfp8_cache,
    compile_fused_mhc_combine_norm_mxfp8,
    fused_mhc_combine_norm_mxfp8_supported,
    launch_fused_mhc_combine_norm_mxfp8,
    mxfp8_scale_nbytes,
)
from . import META

SUPPORTS_FUSED_MHC_COMBINE_NORM_MXFP8 = True

_PREPARED_IMPL_DISPATCH = {
    "pre": _b12x_mhc_pre_impl,
    "post": _b12x_mhc_post_impl,
    "post_pre": _b12x_mhc_post_pre_impl,
}


def run_prepared(operation: str, *args, state, **kwargs):
    """Run a prepared mHC kernel using its materialized ``state``."""
    fn = _PREPARED_IMPL_DISPATCH.get(operation)
    if fn is None:
        raise ValueError(f"unsupported mHC operation {operation!r}")
    return fn(*args, _state=state, **kwargs)


def bind(plan: Plan, **kwargs) -> Binding:
    """Bind caller-owned scratch to a prepared plan."""
    state = require_prepared(plan, "norm.mhc")
    return state.bind(plan=plan, **kwargs)


def clear_caches() -> None:
    """Clear compiled fused mHC combine+norm+MXFP8 caches."""
    clear_fused_mhc_combine_norm_mxfp8_cache()


def is_supported(device=None) -> bool:
    """True on SM120/SM121 with nvidia-cutlass-dsl >= 4.6.0."""
    return default_is_supported(device, requires=META.requires)


__all__ = list(META.entry_points)
