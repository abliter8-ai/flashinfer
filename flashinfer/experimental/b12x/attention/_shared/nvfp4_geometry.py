# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head dimensions and per-CTA value width for paged attention."""

PREFILL_HEAD_DIMS = ((128, 128), (256, 256), (512, 256), (512, 512))
_NVFP4_DECODE_HEAD_DIMS = (*PREFILL_HEAD_DIMS, (192, 128))
_DENSE_HEAD_DIMS = ((256, 256), (192, 128), (128, 128), (64, 64))
WARP_Q_ROWS = 16
MSA_TOPK = 16


def validate_decode_dims(head_dim_qk: int, head_dim_vo: int, packed: bool) -> None:
    dims = _NVFP4_DECODE_HEAD_DIMS if packed else _DENSE_HEAD_DIMS
    if (head_dim_qk, head_dim_vo) not in dims:
        raise ValueError(f"decode requires head dims in {dims}")


def vo_tile_width(head_dim_qk: int, head_dim_vo: int) -> int:
    """Bound the FP32 output fragment without splitting the QK reduction."""
    return 128 if head_dim_qk == 512 else head_dim_vo


def msa_max_union_blocks(q_tokens_per_cta: int) -> int:
    """Return the exact worst-case distinct MSA block count for one prefill CTA."""
    return int(q_tokens_per_cta) * MSA_TOPK


def prefill_grid_geometry(
    group_size: int,
    num_kv_heads: int,
    *,
    head_dim_qk: int = 128,
    head_dim_vo: int = 128,
) -> tuple[int, int, int]:
    """Return heads, tokens and head groups per value tile for NVFP4 prefill."""
    # QK512 uses five producer warps. Stay below nine total warps so the
    # compiler can allocate the full register file needed for Q and O.
    num_q_warps = 2 if head_dim_qk == 512 else 4 if head_dim_vo >= 256 else 8
    q_heads_per_cta = max(
        h
        for h in (1, 2, 4, 8)
        if h <= num_q_warps and group_size % h == 0 and num_q_warps % h == 0
    )
    warps_per_head = num_q_warps // q_heads_per_cta
    q_tokens_per_cta = warps_per_head * WARP_Q_ROWS
    head_groups_per_kv = group_size // q_heads_per_cta
    grid_y = num_kv_heads * head_groups_per_kv
    return q_heads_per_cta, q_tokens_per_cta, grid_y
