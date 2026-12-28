# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 IsoCast v3 compressed paged KV attention and super-block packer.

Ported from Antonio Fiumano (@repne)'s ``repne/isocast`` (Apache-2.0): nested 2+2-bit rotated keys and
centered 4-bit values stored in 128 B-aligned plane-major (SoA) 512-token
super-block pages (``16`` cells of ``32`` tokens per page, ~3.4x smaller KV
than BF16) with 2-bit coarse cell screening, exact sink+tail attention,
online SB0 dual-gauge estimation, and optional LSE output for chunked prefill
merges.

All workspace storage, device-scoped compilation, and split-K/tiling selection
are managed through :mod:`b12x.preparation` and :data:`ISOCAST_TUNING`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="isocast",
    group="attention",
    api_style="planned",
    entry_points=(
        "Binding",
        "CELL_TOKENS",
        "Caps",
        "ISOCAST_TUNING",
        "IsoCastConfig",
        "IsoCastQuery",
        "PAGE_CELLS",
        "PAGE_TOKENS",
        "PagedIsoCastPool",
        "Plan",
        "bind",
        "bisect_and_pack_paged",
        "clear_caches",
        "compute_sb0_gauge",
        "is_supported",
        "plan",
        "plane_specs",
        "run",
        "supports",
        "transform_exact",
    ),
    dtypes=("isocast_v3",),
    provenance=Provenance(
        repo="https://github.com/repne/isocast",
        commit="4ffdb4a",
        paths=("flashinfer/experimental/b12x/attention/isocast/",),
    ),
    test_path="tests/experimental/b12x/attention/test_isocast.py",
    since="1.4.0",
    recipes=("gqa", "qsa"),
    notes=(
        "Pure-CuTeDSL SM120/SM121 IsoCast v3 paged KV decode and super-block "
        "packing (D in {64, 128, 256}, 1 <= G <= 8, 512-token SoA pages) with "
        "Any-Slipper TuningContract over split-K, exact-tail decoupling, and "
        "page-tiled Pass-2."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        CELL_TOKENS,
        ISOCAST_TUNING,
        PAGE_CELLS,
        PAGE_TOKENS,
        Binding,
        Caps,
        IsoCastConfig,
        IsoCastQuery,
        PagedIsoCastPool,
        Plan,
        bind,
        bisect_and_pack_paged,
        clear_caches,
        compute_sb0_gauge,
        is_supported,
        plan,
        plane_specs,
        run,
        supports,
        transform_exact,
    )

install_lazy_api(globals(), META)
