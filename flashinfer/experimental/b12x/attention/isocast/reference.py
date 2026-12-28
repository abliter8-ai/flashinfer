# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch FP32 reference helpers for :mod:`b12x.attention.isocast`."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _make_rademacher_signs_cpu(
    head_dim: int,
    *,
    seed: int = 1337,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (
        torch.randint(0, 2, (int(head_dim),), generator=gen, dtype=torch.float32) * 2.0
        - 1.0
    )
    return signs.contiguous()


def make_rademacher_signs(
    head_dim: int,
    *,
    device: torch.device | str = "cpu",
    seed: int = 1337,
) -> torch.Tensor:
    """Return deterministic Rademacher ``{-1.0, +1.0}`` FP32 signs of shape ``(head_dim,)``.

    Uses seed ``1337`` by default, matching ``repne/isocast`` ``get_rademacher``.
    """
    signs = _make_rademacher_signs_cpu(head_dim, seed=seed)
    return signs.to(device=device, dtype=torch.float32).contiguous()


def fwht_block64(x: torch.Tensor) -> torch.Tensor:
    """Normalized block-64 Fast Walsh-Hadamard Transform along the last dimension."""
    shape = x.shape
    d = shape[-1]
    if d % 64 != 0:
        raise ValueError(f"fwht_block64 requires last dim divisible by 64, got {d}")
    y = x.to(torch.float32).reshape(-1, d // 64, 64)
    h = 1
    while h < 64:
        y = y.reshape(-1, d // 64, 64 // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(-1, d // 64, 64)
        h *= 2
    return (y * (1.0 / math.sqrt(64.0))).reshape(shape)


def _inv_stride_interleave(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    blocks = d // 64
    if blocks <= 1:
        return x
    return x.reshape(*x.shape[:-1], blocks, 64).transpose(-2, -1).reshape(x.shape)


def bisect_axis_raw_cpu(
    head_dim: int,
    *,
    lam_v: float = 0.75,
    phase_cluster: bool = False,
    use_stride: bool = False,
) -> torch.Tensor:
    """Return the 1D FP32 CPU bisection axis (zero CUDA allocations for materialize)."""
    if head_dim not in (64, 128, 256):
        raise ValueError(f"head_dim must be in (64, 128, 256), got {head_dim}")
    d_full = (2 * head_dim) if lam_v > 0.0 else head_dim
    gen = torch.Generator(device="cpu").manual_seed(11)
    base = F.normalize(
        torch.randn(d_full, 1, generator=gen, dtype=torch.float32), dim=-2
    ).squeeze(-1)
    rad_signs = _make_rademacher_signs_cpu(head_dim)

    def _rot_inv(vec: torch.Tensor) -> torch.Tensor:
        y = fwht_block64(vec.view(1, 1, 1, head_dim)) * rad_signs
        if use_stride:
            y = _inv_stride_interleave(y)
        return y.reshape(head_dim)

    ax_k = base[:head_dim] if phase_cluster else _rot_inv(base[:head_dim])
    if lam_v > 0.0:
        ax_v = _rot_inv(base[head_dim:])
        out = torch.cat((ax_k, ax_v), dim=0)
    else:
        out = ax_k
    return out.to(dtype=torch.float32).contiguous()


def exact_gqa_decode_reference(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 dense GQA decode attention reference.

    Args:
        q: ``[B, H_q, 1, D]`` query tensor.
        k_all: ``[B, H_kv, S, D]`` full key sequence (far + exact + optional new token).
        v_all: ``[B, H_kv, S, D]`` full value sequence.
        softmax_scale: Defaults to ``1 / sqrt(D)``.
        return_lse: If True, also return natural-log ``lse`` of shape ``[B, H_q]``.
    """
    b, h_q, t_q, d = q.shape
    if t_q != 1:
        raise ValueError(f"exact_gqa_decode_reference expects T_q == 1, got {t_q}")
    h_kv = k_all.shape[1]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    g = h_q // h_kv
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    qf = q.to(torch.float32).reshape(b, h_kv, g, d)
    kf = k_all.to(torch.float32)
    vf = v_all.to(torch.float32)
    logits = torch.einsum("bhgd,bhsd->bhgs", qf, kf) * scale
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhgs,bhsd->bhgd", probs, vf).reshape(b, 1, h_q, d)
    if return_lse:
        return out.to(q.dtype), lse.reshape(b, h_q)
    return out.to(q.dtype)


__all__ = [
    "bisect_axis_raw_cpu",
    "exact_gqa_decode_reference",
    "fwht_block64",
    "make_rademacher_signs",
]
