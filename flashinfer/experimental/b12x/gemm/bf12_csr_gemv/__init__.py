"""Bit-exact lossless BF12 + CSR Tensor-Core GEMV for SM12x.

Packs a contiguous ``[N, K]`` BF16 weight matrix losslessly into a 12-bit dense
payload (8-bit sign-mantissa plus 4-bit exponent code over a 15-entry exponent
table plus code ``15`` for zero/outlier slots) and a CSR outlier list storing
exact 16-bit BF16 values for elements whose exponent falls outside the table.
The packed weight layout ``[N // 16, K // 128, 3072]`` is shared across all
batch sizes ``M``.

Execution supports ``M == 0`` (no-op), ``M = 1..128`` in a single CuTe-DSL
launch with warp-distributed FP32 CSR outlier accumulation, and ``M > 128`` by
tiling rows in chunks of 128 without steady-state GPU allocations.  Outputs may
be ``torch.bfloat16`` or ``torch.float32``.  Both a direct :func:`bf12_csr_gemv`
entry point and the :class:`Plan` / ``PreparationSession`` lifecycle
(:func:`query_from_call`, :func:`plan`, :func:`bind`, :func:`mm`) are provided.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="bf12_csr_gemv",
    group="gemm",
    api_style="planned",
    entry_points=(
        "BF12CSRWeight",
        "BF12CSRGemvQuery",
        "BF12CSRGemvConfig",
        "Plan",
        "MAX_SINGLE_LAUNCH_M",
        "pack_bf12_csr_weight",
        "unpack_bf12_csr_weight",
        "select_schedule",
        "compile_bf12_csr_gemv",
        "bf12_csr_gemv",
        "query_from_call",
        "plan",
        "bind",
        "mm",
        "is_supported",
        "clear_caches",
    ),
    archs=("sm120a", "sm121a"),
    dtypes=("bf16", "fp32"),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="5aaca4232",
        paths=(
            "flashinfer/experimental/b12x/gemm/bf12_csr_gemv/",
            "flashinfer/experimental/b12x/gemm/bf16_gemv/",
        ),
    ),
    test_path="tests/experimental/b12x/gemm/test_bf12_csr_gemv.py",
    since="1.3.0",
    notes="Bit-exact lossless BF12 dense + CSR outlier Tensor-Core GEMV.",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        BF12CSRGemvConfig,
        BF12CSRGemvQuery,
        BF12CSRWeight,
        MAX_SINGLE_LAUNCH_M,
        Plan,
        bf12_csr_gemv,
        bind,
        clear_caches,
        compile_bf12_csr_gemv,
        is_supported,
        mm,
        pack_bf12_csr_weight,
        plan,
        query_from_call,
        select_schedule,
        unpack_bf12_csr_weight,
    )

install_lazy_api(globals(), META)
