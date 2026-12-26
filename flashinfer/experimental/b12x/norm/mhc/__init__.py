"""mHC residual for SM12x: fused RMSNorm + hyper-connection mixing +
projection (DeepSeek-style), BF16 with TF32 projection paths.

Each declaration owns one operation and exact planned nonempty M:
``run_pre`` (residual -> mixed input + carry), ``run_post`` (output mix-back),
``run_post_pre`` (fused post+pre), or ``run_collapse`` (weighted/uniform stream
contraction). Sinkhorn-normalized mix matrices; mix constants are exposed as
``MIXES`` / ``MULT`` / ``PARTIALS``.

V4.1 lagged mixing is a paired prepared invocation: pass incoming FP32
``pre_mix[tokens,4]`` and a disjoint caller-owned FP32 ``pre_out[tokens,4]``
to ``run_pre`` or ``run_post_pre``. The retained native producer performs the
BF16 collapse and the finalizer then applies optional RMSNorm; each call still
returns exactly ``residual, post, comb, y`` while writing next-layer
coefficients to ``pre_out``.

``plan(Caps(...), invocation=...)`` is allocation-free. ``PreparationSession``
selects and primes the complete plan before ``bind`` builds scratch views.
Functional operations carry the same opaque prepared reference through eager,
torch.compile and graph capture. Fully bound operations expose scratch and
output mutations to compilation without allocating buffers. Bind partials,
residual, normalized output, post and comb storage, plus ``pre_out`` for lagged
mixing. ``run_post`` also supports a caller-owned ``out`` through compilation.
Bindings carry their own prepared plan; there is no implicit runtime
configuration path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="mhc",
    group="norm",
    api_style="planned",
    entry_points=(
        "Caps",
        "Plan",
        "Binding",
        "MhcConfig",
        "MhcQuery",
        "plan",
        "bind",
        "run_pre",
        "run_post",
        "run_post_pre",
        "run_collapse",
        "MIXES",
        "MULT",
        "PARTIALS",
        "DEFAULT_SPLIT_K",
        "DEFAULT_BLOCK_K",
        "DEFAULT_BLOCK_H",
        "CLUSTER_AR_MHC_MAX_TOKENS",
        "MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE",
        "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18",
        "NONLAGGED_AR_MHC_MAX_TOKENS",
        "NONLAGGED_AR_MHC_PARTIAL_COLS",
        "ReadOnlyFnFusedM18",
        "SPLIT_LAGGED_FUSED_MAX_TOKENS",
        "SPLIT_LAGGED_MAX_TOKENS",
        "bound_op",
        "bound_mxfp8_op",
        "cluster_allreduce_cluster_size",
        "cluster_allreduce_transport",
        "compile_cluster_allreduce_post_y_norm",
        "compile_cluster_post_y_norm",
        "compile_nonlagged_allreduce_mhc",
        "compile_readonly_fn_sinkhorn",
        "mhc_posty_early_pdl_enabled",
        "mhc_ro_k_steps",
        "nonlagged_ar_mhc_partials_shape",
        "nonlagged_ar_mhc_tile_and_splits",
        "oneshot_channel_sentinel_params",
        "post_op",
        "post_pre_inplace",
        "post_pre_lagged_inplace",
        "post_pre_lagged_inplace_mxfp8",
        "readonly_fn_fused_m18_grid_ctas",
        "run_prepared",
        "split_lagged_cluster_size",
        "split_lagged_partials_shape",
        "supports_cluster_allreduce_post_y_norm",
        "supports_fused_finalize_mxfp8",
        "supports_inplace_post_pre",
        "supports_nonlagged_allreduce_mhc",
        "supports_split_lagged",
        "FusedMhcCombineNormMxfp8Caps",
        "FusedMhcCombineNormMxfp8Kernel",
        "FusedMhcCombineNormMxfp8Query",
        "SUPPORTS_FUSED_MHC_COMBINE_NORM_MXFP8",
        "plan_combine_norm_mxfp8",
        "run_combine_norm_mxfp8",
        "compile_fused_mhc_combine_norm_mxfp8",
        "launch_fused_mhc_combine_norm_mxfp8",
        "fused_mhc_combine_norm_mxfp8_supported",
        "mxfp8_scale_nbytes",
        "clear_fused_mhc_combine_norm_mxfp8_cache",
        "clear_caches",
        "is_supported",
    ),
    dtypes=("bf16",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="6627d342",
        paths=(
            "b12x/integration/residual.py",
            "b12x/integration/residual_kernels.py",
        ),
    ),
    test_path="tests/experimental/b12x/norm/test_mhc.py",
    since="0.7.0",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        DEFAULT_BLOCK_H,
        DEFAULT_BLOCK_K,
        DEFAULT_SPLIT_K,
        MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE,
        MIXES,
        MULT,
        NONLAGGED_AR_MHC_MAX_TOKENS,
        NONLAGGED_AR_MHC_PARTIAL_COLS,
        PARTIALS,
        Binding,
        Caps,
        MhcConfig,
        MhcQuery,
        Plan,
        bind,
        compile_nonlagged_allreduce_mhc,
        is_supported,
        nonlagged_ar_mhc_partials_shape,
        nonlagged_ar_mhc_tile_and_splits,
        plan,
        run_post,
        run_post_pre,
        run_pre,
        run_collapse,
        supports_nonlagged_allreduce_mhc,
    )

install_lazy_api(globals(), META)
