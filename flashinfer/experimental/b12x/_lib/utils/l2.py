# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CUDA L2 cache capacity queries and deterministic fallbacks.

Kept free of top-level ``torch``, ``cutlass``, and ``cuda`` imports so pure-Python
tuning contracts can resolve L2 thresholds without pulling runtime modules into
their source fingerprints.
"""

from __future__ import annotations

import os
import sys

DEFAULT_L2_CACHE_BYTES = 96 << 20
DEFAULT_SM121_L2_CACHE_BYTES = 24 << 20

_CUDA_L2_CACHE: dict[int, tuple[int | None, tuple[int, int] | None]] = {}


def _parse_compute_capability(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(type(v) is int and v >= 0 for v in value)
    ):
        return (value[0], value[1])
    return None


def default_l2_cache_bytes_for_capability(
    compute_capability: tuple[int, int] | None,
) -> int:
    """Return the fallback L2 cache capacity in bytes for ``compute_capability``."""
    cap = _parse_compute_capability(compute_capability)
    if cap == (12, 1):
        return DEFAULT_SM121_L2_CACHE_BYTES
    return DEFAULT_L2_CACHE_BYTES


def _extract_capability_and_l2(
    device: object,
) -> tuple[tuple[int, int] | None, int | None, bool]:
    """Extract ``(compute_capability, positive_l2_bytes, saw_l2_attr)`` from a descriptor."""
    identity = getattr(device, "identity", None)
    targets = (identity, device) if identity is not None else (device,)

    saw_l2_attr = False
    l2_bytes: int | None = None
    for target in targets:
        for attr in ("l2_cache_size", "L2_cache_size"):
            val = getattr(target, attr, None)
            if type(val) is int:
                saw_l2_attr = True
                if val > 0:
                    l2_bytes = val
                    break
        if l2_bytes is not None:
            break

    cap: tuple[int, int] | None = None
    for target in targets:
        cap = _parse_compute_capability(getattr(target, "compute_capability", None))
        if cap is not None:
            break
        major = getattr(target, "major", None)
        minor = getattr(target, "minor", None)
        if type(major) is int and type(minor) is int and major >= 0 and minor >= 0:
            cap = (major, minor)
            break

    return cap, l2_bytes, saw_l2_attr


def _parse_cuda_ordinal(device: object) -> tuple[bool, int | None]:
    """Return ``(is_cuda_specifier, explicit_ordinal)`` for a live CUDA device argument."""
    if type(device) is int:
        return (True, device) if device >= 0 else (False, None)
    if isinstance(device, str):
        text = device.strip().lower()
        if text == "cuda":
            return True, None
        if text.startswith("cuda:"):
            suffix = text[5:]
            if suffix.isdigit():
                return True, int(suffix)
        return False, None
    if getattr(device, "type", None) == "cuda":
        idx = getattr(device, "index", None)
        if type(idx) is int and idx >= 0:
            return True, idx
        return True, None
    return False, None


def _offline_compile_ordinal() -> int | None:
    # Mirrors b12x._lib.utils.device._default_cuda_ordinal / _offline_compile_active
    # without importing device.py (which requires torch and cutlass at module scope).
    compiler = sys.modules.get("b12x._lib.compiler") or sys.modules.get(
        "flashinfer.experimental.b12x._lib.compiler"
    )
    if compiler is not None:
        offline = getattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        if type(offline) is int and offline >= 0:
            return offline
    env_ordinal = os.environ.get("B12X_OFFLINE_COMPILE_DEVICE_ORDINAL")
    if env_ordinal and env_ordinal.isdigit():
        return int(env_ordinal)
    return None


def _default_cuda_ordinal(torch_mod: object) -> int | None:
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return None
    if cuda_mod.is_initialized():
        return int(cuda_mod.current_device())
    return _offline_compile_ordinal()


def _is_unpatched_torch_get_device_properties(fn: object) -> bool:
    return (
        getattr(fn, "__module__", None) == "torch.cuda"
        and getattr(fn, "__qualname__", None) == "get_device_properties"
        and _offline_compile_ordinal() is None
    )


def _query_cuda_l2_cache_bytes(
    ordinal: int | None,
) -> tuple[int | None, tuple[int, int] | None]:
    try:
        import torch
    except ImportError:
        return None, None

    try:
        if not torch.cuda.is_available():
            return None, None
        idx = _default_cuda_ordinal(torch) if ordinal is None else int(ordinal)
        if idx is None:
            return None, None
        get_props = torch.cuda.get_device_properties
        use_cache = _is_unpatched_torch_get_device_properties(get_props)
        if use_cache:
            cached = _CUDA_L2_CACHE.get(idx)
            if cached is not None:
                return cached
        props = get_props(idx)
    except (AssertionError, RuntimeError, ValueError, TypeError, AttributeError):
        return None, None

    prop_cap: tuple[int, int] | None = None
    major = getattr(props, "major", None)
    minor = getattr(props, "minor", None)
    if type(major) is int and type(minor) is int and major >= 0 and minor >= 0:
        prop_cap = (major, minor)

    l2_val: int | None = None
    for attr in ("L2_cache_size", "l2_cache_size"):
        val = getattr(props, attr, None)
        if type(val) is int and val > 0:
            l2_val = val
            break

    result = (l2_val, prop_cap)
    if use_cache:
        _CUDA_L2_CACHE[idx] = result
    return result


def resolve_l2_cache_bytes(
    device: object | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
    l2_cache_size: int | None = None,
) -> int:
    """Resolve L2 cache capacity in bytes with deterministic deviceless fallback.

    Resolution order:
    1. Explicit ``l2_cache_size`` when positive; non-positive values fall back by
       compute capability (24 MiB on SM121, 96 MiB otherwise).
    2. Explicit ``l2_cache_size`` / ``L2_cache_size`` attribute on ``device`` or
       ``device.identity``.
    3. Live ``torch.cuda.get_device_properties(ordinal).L2_cache_size`` when
       ``device`` names a CUDA device, or when ``device`` and
       ``compute_capability`` are both omitted and CUDA is already initialized
       (or an offline compile worker ordinal is pinned). Index-less ``"cuda"``,
       ``torch.device("cuda")``, and ``None`` never trigger CUDA lazy
       initialization on an uninitialized runtime.
    4. Architecture fallback: 24 MiB on ``(12, 1)``, 96 MiB otherwise. When a
       live CUDA device probe supplies ``(major, minor)`` but reports a
       non-positive ``L2_cache_size``, the probed capability takes precedence
       over a caller-supplied fallback ``compute_capability``.

    Abstract descriptors such as ``DeviceIdentity`` never probe local host CUDA
    hardware when they do not carry a CUDA device specifier.
    """
    cap = _parse_compute_capability(compute_capability)

    if l2_cache_size is not None:
        if isinstance(l2_cache_size, bool) or not isinstance(l2_cache_size, int):
            raise TypeError(
                f"l2_cache_size must be an int or None, got {l2_cache_size!r}"
            )
        if l2_cache_size > 0:
            return int(l2_cache_size)
        if cap is None and device is not None:
            dev_cap, _, _ = _extract_capability_and_l2(device)
            cap = dev_cap
        return default_l2_cache_bytes_for_capability(cap)

    if device is not None:
        dev_cap, dev_l2, saw_l2_attr = _extract_capability_and_l2(device)
        if dev_l2 is not None:
            return dev_l2
        if cap is None:
            cap = dev_cap
        if saw_l2_attr:
            return default_l2_cache_bytes_for_capability(cap)
        is_cuda, ordinal = _parse_cuda_ordinal(device)
        if is_cuda:
            queried_l2, prop_cap = _query_cuda_l2_cache_bytes(ordinal)
            if queried_l2 is not None:
                return queried_l2
            if prop_cap is not None:
                cap = prop_cap
        return default_l2_cache_bytes_for_capability(cap)

    if cap is not None:
        return default_l2_cache_bytes_for_capability(cap)

    queried_l2, prop_cap = _query_cuda_l2_cache_bytes(None)
    if queried_l2 is not None:
        return queried_l2
    return default_l2_cache_bytes_for_capability(prop_cap)


def get_l2_cache_size(device: object | None = None) -> int:
    """Return the L2 cache size in bytes for ``device``.

    Passing an explicit CUDA ordinal (e.g. ``0`` or ``torch.device("cuda", 0)``)
    queries that device when CUDA is available. Passing ``None``, ``"cuda"``, or
    ``torch.device("cuda")`` queries the current device only when CUDA is
    already initialized (or an offline compile worker ordinal is pinned) and
    never triggers CUDA lazy initialization.
    """
    return resolve_l2_cache_bytes(device)


def l2_working_set_threshold_bytes(l2_cache_bytes: int) -> int:
    """Return the two-thirds L2 working-set threshold ``(2 * l2_cache_bytes) // 3``.

    Equals 64 MiB on 96 MiB L2, 32 MiB on 48 MiB L2, and 16 MiB on 24 MiB L2.
    """
    if (
        isinstance(l2_cache_bytes, bool)
        or not isinstance(l2_cache_bytes, int)
        or l2_cache_bytes <= 0
    ):
        raise ValueError(
            f"l2_cache_bytes must be a positive integer, got {l2_cache_bytes!r}"
        )
    return (2 * l2_cache_bytes) // 3
