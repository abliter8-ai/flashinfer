"""MoE ops for b12x.

- ``fused_moe``: fused tensor-parallel routed-expert FFN (route -> FC1 ->
  activation -> FC2 -> scatter); recipes nvfp4/w4a8_mx/w4a8_nvfp4/w6a8_mx/
  w8a8_mx/w4a16, including the canonical TP-independent ``b12x_trellis``
  checkpoint encoding.
- ``ep_moe``: expert-parallel MoE (replicated input -> local partial;
  cross-rank reduction is the caller's job, typically ``comm.pcie``).
- ``situ_moe``: fused route-weighted SiTU MoE for Inkling 2 Mini (NVFP4 with
  optional zero-scratch inline CSF scale decoding, and native MXFP8 MMA).
"""

from __future__ import annotations

import importlib
from typing import Any

_OP_MODULES = ("fused_moe", "combine_norm", "ep_moe", "situ_moe")
_MODULE_ALIASES = {"decode": "b12x.decode"}
_SUBMODULES = (*_OP_MODULES, *_MODULE_ALIASES)


def __getattr__(name: str) -> Any:
    if name in _OP_MODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _MODULE_ALIASES:
        module = importlib.import_module(_MODULE_ALIASES[name])
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(_SUBMODULES)


__all__ = list(_SUBMODULES)
