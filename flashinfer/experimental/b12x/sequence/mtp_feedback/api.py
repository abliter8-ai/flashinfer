"""Public surface for :mod:`b12x.sequence.mtp_feedback`."""

from __future__ import annotations

from ..._lib.gating import default_is_supported

from . import reference
from ._impl import Binding, Caps, Plan, bind, plan, run
from ._kernels import run_mtp_feedback
from ._preparation import invocation_from_tensors
from ._tuning import MtpFeedbackConfig, MtpFeedbackQuery


def is_supported(device=None) -> bool:
    """True on supported b12x devices with CuTe DSL and Triton available."""
    return default_is_supported(device, requires=("triton",))


__all__ = [
    "Caps",
    "Plan",
    "Binding",
    "MtpFeedbackConfig",
    "MtpFeedbackQuery",
    "plan",
    "invocation_from_tensors",
    "bind",
    "run",
    "run_mtp_feedback",
    "reference",
    "is_supported",
]
