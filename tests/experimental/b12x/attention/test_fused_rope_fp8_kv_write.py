# Copyright (c) 2025 by the b12x authors.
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

"""CPU contract, offline SM120 compile, and SM120 GPU parity tests for FusedRopeFp8KvWriteKernel."""

from __future__ import annotations

import ast
import inspect
import math
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest
import torch

import b12x.attention._fused_rope_fp8_kv_write as mod
from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    load_programs,
    plan_compilations,
    program_keys,
    retain_compiled_programs,
)
from b12x._lib.program_cache import (
    _MAPPING_CACHES,
    discard_added_programs,
    program_cache_snapshot,
)
from b12x.attention import paged_kv_write
from b12x.attention._fused_rope_fp8_kv_write import (
    FUSED_ROPE_FP8_KV_MAX_GRID_CTAS,
    FUSED_ROPE_FP8_KV_MAX_TOKENS,
    FusedRopeFp8KvWriteKernel,
    _compute_runtime_grid_ctas,
    clear_fused_rope_fp8_kv_write_cache,
    compile_fused_rope_fp8_kv_write,
    fused_rope_fp8_kv_write_supported,
    is_supported,
    launch_fused_rope_fp8_kv_write,
)
from b12x.attention._shared import static_fp8_quant
from b12x.preparation import PreparationSession, PreparedCall


def _make_early_release_copy_producer(n_words: int):
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint32
    from b12x._lib.intrinsics.memory import ld_global_u32, st_global_u32

    class _EarlyReleaseCopyProducer:
        def __init__(self, words: int):
            self.n_words = int(words)

        @cute.jit
        def __call__(self, src_ptr, dst_ptr, scratch_ptr, stream):
            grid = (self.n_words + 255) // 256
            self.kernel(src_ptr, dst_ptr, scratch_ptr).launch(
                grid=(grid, 1, 1), block=(256, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, src_ptr, dst_ptr, scratch_ptr):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            idx = Int32(bid) * Int32(256) + Int32(tid)
            if idx < Int32(self.n_words):
                off = Int64(idx) * Int64(4)
                val = ld_global_u32(src_ptr.toint() + off)
                st_global_u32(dst_ptr.toint() + off, val)
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()
            # Post-release epilogue writes only an unrelated scratch word so the
            # downstream PDL consumer overlaps with the producer epilogue.
            if idx == Int32(0):
                acc = ld_global_u32(scratch_ptr.toint())
                for step in range(64):
                    acc = (acc * Uint32(1664525) + Uint32(1013904223)) ^ Uint32(step)
                st_global_u32(scratch_ptr.toint(), acc)

    return _EarlyReleaseCopyProducer(n_words)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    dev = torch.device("cuda", torch.cuda.current_device())
    if not is_supported(dev):
        pytest.skip("SM120/SM121 Blackwell GPU required")
    return dev


def _make_cos_sin_cache(
    max_pos: int, rotary_dim: int, device: torch.device, *, theta: float = 10000.0
) -> torch.Tensor:
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, dtype=torch.float64, device=device) / half)
    )
    t = torch.arange(max_pos, dtype=torch.float64, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(torch.float32).contiguous()


def _ref_rmsnorm_f64(
    x_bf16: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    eps: float,
    weight_offset: float,
) -> torch.Tensor:
    xf = x_bf16.to(torch.float64)
    mean_sq = (xf * xf).mean(dim=-1, keepdim=True)
    eps_f32 = float(torch.tensor(eps, dtype=torch.float32).item())
    denom = mean_sq + eps_f32
    inv_rms = torch.where(denom == 0.0, 0.0, torch.rsqrt(denom))
    normed = (xf * inv_rms).to(torch.float32)
    if weight is not None:
        wf = weight.to(torch.float32) + float(weight_offset)
        normed = normed * wf.view(1, 1, -1)
    return normed


def _ref_rope_f32(
    x_f32: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    *,
    rotary_dim: int,
    rope_style: str,
) -> torch.Tensor:
    if rotary_dim == 0:
        return x_f32
    assert cos_sin_cache is not None and positions is not None
    max_pos = int(cos_sin_cache.shape[0])
    if max_pos == 0:
        return x_f32.clone()
    out = x_f32.clone()
    pos_i64 = positions.to(torch.int64)
    valid = (pos_i64 >= 0) & (pos_i64 < max_pos)
    safe_pos = torch.where(valid, pos_i64, torch.zeros_like(pos_i64))
    cs = cos_sin_cache.index_select(0, safe_pos)
    half = rotary_dim // 2
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half:].unsqueeze(1)
    mask = valid.view(-1, 1, 1)
    if rope_style == "neox":
        x1 = x_f32[..., :half]
        x2 = x_f32[..., half:rotary_dim]
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        out[..., :half] = torch.where(mask, r1, x1)
        out[..., half:rotary_dim] = torch.where(mask, r2, x2)
    else:
        x_rot = x_f32[..., :rotary_dim].view(x_f32.shape[0], x_f32.shape[1], half, 2)
        x0 = x_rot[..., 0]
        x1 = x_rot[..., 1]
        r0 = x0 * c - x1 * s
        r1 = x1 * c + x0 * s
        rot_out = torch.stack([r0, r1], dim=-1).reshape(
            x_f32.shape[0], x_f32.shape[1], rotary_dim
        )
        out[..., :rotary_dim] = torch.where(mask, rot_out, x_f32[..., :rotary_dim])
    return out


def _ref_transform_heads_bf16(
    x_bf16: torch.Tensor,
    *,
    weight: torch.Tensor | None,
    has_norm: bool,
    eps: float,
    weight_offset: float,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    rotary_dim: int,
    rope_style: str,
) -> torch.Tensor:
    if not has_norm and rotary_dim == 0:
        return x_bf16.clone()
    if has_norm:
        xf = _ref_rmsnorm_f64(x_bf16, weight, eps=eps, weight_offset=weight_offset)
    else:
        xf = x_bf16.to(torch.float32)
    if rotary_dim > 0:
        xf = _ref_rope_f32(
            xf,
            cos_sin_cache,
            positions,
            rotary_dim=rotary_dim,
            rope_style=rope_style,
        )
    return xf.to(torch.bfloat16)


@contextmanager
def _prepared_paged_kv_write(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
):
    kv_dtype = (
        torch.float8_e4m3fn
        if k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        else torch.bfloat16
    )
    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=key.device,
            num_kv_heads=int(key.shape[1]),
            head_dim_k=int(key.shape[2]),
            head_dim_v=int(value.shape[2]),
            page_size=int(k_cache.shape[1]),
            kv_dtype=kv_dtype,
        )
    )
    args = dict(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping.to(torch.int64).contiguous(),
        k_scale=k_scale,
        v_scale=v_scale,
    )
    with PreparationSession(
        device=key.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="paged_kv_write",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(**args)
                    ),
                ),
            )
        )
        session.freeze()
        yield decl


def _run_staged_kv_write_oracle(
    *,
    key_bf16: torch.Tensor,
    value_bf16: torch.Tensor,
    k_cache_init: torch.Tensor,
    v_cache_init: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    kc = k_cache_init.clone()
    vc = v_cache_init.clone()
    cap = int(kc.shape[0]) * int(kc.shape[1])
    raw_i64 = slot_mapping.to(torch.int64).contiguous()
    # Mask out-of-capacity slots to -1 so the staged oracle never receives
    # positive out-of-bounds slot indices regardless of upstream bounds checks.
    oracle_slots = torch.where(
        (raw_i64 >= 0) & (raw_i64 < cap),
        raw_i64,
        torch.full_like(raw_i64, -1),
    )
    with _prepared_paged_kv_write(
        key=key_bf16,
        value=value_bf16,
        k_cache=kc,
        v_cache=vc,
        slot_mapping=oracle_slots,
        k_scale=k_scale,
        v_scale=v_scale,
    ) as decl:
        paged_kv_write.run(
            decl,
            key=key_bf16,
            value=value_bf16,
            k_cache=kc,
            v_cache=vc,
            slot_mapping=oracle_slots,
            k_scale=k_scale,
            v_scale=v_scale,
        )
    return kc, vc


def _run_static_fp8_q_oracle(
    q_bf16: torch.Tensor, q_scale: torch.Tensor
) -> torch.Tensor:
    q_c = q_bf16.contiguous()
    out = torch.empty(q_c.shape, dtype=torch.float8_e4m3fn, device=q_c.device)
    binding = static_fp8_quant.bind(
        source=q_c, output=out, scale=q_scale, max_numel=q_c.numel()
    )
    launcher = static_fp8_quant.resolve_static_fp8_quant_launcher(binding=binding)
    launcher.run(binding)
    return out


# =============================================================================
# CPU Contract, Validation, AST, Cache, and Offline SM120 Compile Tests
# =============================================================================


def test_supported_gating_cpu():
    with mock.patch.object(mod, "default_is_supported", return_value=True) as m_true:
        assert is_supported("cuda:0") is True
        m_true.assert_called_once_with("cuda:0")
    with mock.patch.object(mod, "default_is_supported", return_value=False) as m_false:
        assert is_supported(None) is False
        m_false.assert_called_once_with(None)
    with pytest.raises(TypeError, match="bool"):
        is_supported(True)

    # Device-free geometry predicate accepts num_tokens >= 0 (matching launch T=0 no-op)
    assert fused_rope_fp8_kv_write_supported(
        num_tokens=0, num_q_heads=32, num_kv_heads=4, head_dim_k=128, rotary_dim=64
    )
    assert fused_rope_fp8_kv_write_supported(
        num_tokens=16, num_q_heads=32, num_kv_heads=4, head_dim_k=128, rotary_dim=64
    )
    assert not fused_rope_fp8_kv_write_supported(
        num_tokens=-1, num_q_heads=32, num_kv_heads=4, head_dim_k=128, rotary_dim=64
    )
    assert not fused_rope_fp8_kv_write_supported(
        num_tokens=16, num_q_heads=32, num_kv_heads=4, head_dim_k=96, rotary_dim=64
    )
    assert not fused_rope_fp8_kv_write_supported(
        num_tokens=16,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_k=128,
        rotary_dim=96,
        rope_style="neox",
    )
    # Per-token task count overflow rejected
    assert not fused_rope_fp8_kv_write_supported(
        num_tokens=1,
        num_q_heads=1,
        num_kv_heads=1 << 30,
        head_dim_k=64,
        rotary_dim=0,
    )


def test_kernel_param_validation_cpu():
    k = FusedRopeFp8KvWriteKernel(
        max_tokens=16,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_k=128,
        head_dim_v=128,
        page_size=64,
        rotary_dim=64,
        rope_style="neox",
        kv_dtype="float8_e4m3fn",
    )
    assert k.v_k == 4 and k.v_v == 4 and k.neox_shfl_delta == 8

    for kw in (
        {"max_tokens": True},
        {"num_q_heads": True},
        {"num_kv_heads": False},
        {"head_dim_k": True},
        {"head_dim_v": True},
        {"page_size": True},
        {"rotary_dim": False},
    ):
        base = dict(
            max_tokens=4,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_k=128,
            head_dim_v=128,
            page_size=16,
            rotary_dim=64,
        )
        base.update(kw)
        with pytest.raises(ValueError):
            FusedRopeFp8KvWriteKernel(**base)

    for bkw in (
        "has_q_norm",
        "has_k_norm",
        "has_v_norm",
        "emit_q_bf16",
        "emit_q_fp8",
        "emit_k_bf16",
        "emit_v_bf16",
        "positions_i64",
        "slot_mapping_i64",
        "fp64_norm",
        "use_pdl",
    ):
        with pytest.raises(TypeError):
            FusedRopeFp8KvWriteKernel(
                max_tokens=4,
                num_q_heads=8,
                num_kv_heads=2,
                head_dim_k=128,
                head_dim_v=128,
                page_size=16,
                rotary_dim=64,
                **{bkw: 1},
            )

    for bad in (
        {"max_tokens": 0},
        {"max_tokens": FUSED_ROPE_FP8_KV_MAX_TOKENS + 1},
        {"num_q_heads": 0},
        {"num_kv_heads": 0},
        {"num_q_heads": 1, "num_kv_heads": 1 << 30},
        {"head_dim_k": 96},
        {"head_dim_v": 192},
        {"page_size": 0},
        {"rotary_dim": 96, "rope_style": "neox"},
        {"rotary_dim": 63, "rope_style": "interleaved"},
        {"rotary_dim": 144, "head_dim_k": 128, "rope_style": "interleaved"},
        {"rope_style": "polar"},
        {"kv_dtype": "float16"},
        {"q_norm_weight_dtype": "float16"},
        {"emit_q_bf16": False, "emit_q_fp8": False},
    ):
        base = dict(
            max_tokens=4,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_k=128,
            head_dim_v=128,
            page_size=16,
            rotary_dim=64,
        )
        base.update(bad)
        with pytest.raises(ValueError):
            FusedRopeFp8KvWriteKernel(**base)

    # compile_fused_rope_fp8_kv_write validates raw params BEFORE canonicalization
    with pytest.raises(ValueError, match="rope_style"):
        compile_fused_rope_fp8_kv_write(
            max_tokens=4,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_k=128,
            rotary_dim=0,
            rope_style="invalid",
            device_ordinal=0,
        )
    with pytest.raises(ValueError, match="q_norm_weight_dtype"):
        compile_fused_rope_fp8_kv_write(
            max_tokens=4,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_k=128,
            rotary_dim=64,
            has_q_norm=False,
            q_norm_weight_dtype="float16",
            device_ordinal=0,
        )

    k0 = FusedRopeFp8KvWriteKernel(
        max_tokens=4,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_k=128,
        head_dim_v=128,
        page_size=16,
        rotary_dim=0,
        rope_style="interleaved",
        positions_i64=True,
        has_q_norm=False,
        q_norm_weight_dtype="float32",
    )
    assert k0.rope_style == "neox"
    assert k0.positions_i64 is False
    assert k0.q_norm_weight_dtype == "bfloat16"


def test_grid_stride_cap_cpu():
    assert _compute_runtime_grid_ctas(0, 32, 8) == 0
    assert _compute_runtime_grid_ctas(1, 2, 1) == 1
    assert _compute_runtime_grid_ctas(1, 32, 4) == 5
    assert _compute_runtime_grid_ctas(4096, 32, 8) == FUSED_ROPE_FP8_KV_MAX_GRID_CTAS


def test_launch_validation_alignment_and_aliasing_cpu():
    T, Hq, Hkv, Dk, Dv, P, B = 4, 8, 2, 128, 128, 2, 16
    qkv = torch.empty((T, Hq + 2 * Hkv, Dk), dtype=torch.bfloat16)
    q = qkv[:, :Hq, :]
    k = qkv[:, Hq : Hq + Hkv, :]
    v = qkv[:, Hq + Hkv :, :]
    kv_hybrid = torch.empty((P, 2, B, Hkv, Dk), dtype=torch.uint8)
    k_cache = kv_hybrid[:, 0]
    v_cache = kv_hybrid[:, 1]
    slot = torch.arange(T, dtype=torch.int64)
    pos = torch.arange(T, dtype=torch.int64)
    cs = torch.zeros((16, 64), dtype=torch.float32)
    ks = torch.tensor([1.0], dtype=torch.float32)
    vs = torch.tensor([1.0], dtype=torch.float32)

    # Valid fused QKV + [P, 2, B, H, D] + exact in-place q_out==q passes all checks up to CUDA device check
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    # Valid [P, B, 2, H, D] slot-interleaved and [P, B, H, 2, D] head-interleaved KV caches accepted
    kv_slot_inter = torch.empty((P, B, 2, Hkv, Dk), dtype=torch.uint8)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            kv_slot_inter[:, :, 0],
            kv_slot_inter[:, :, 1],
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    kv_head_inter = torch.empty((P, B, Hkv, 2, Dk), dtype=torch.uint8)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            kv_head_inter[:, :, :, 0],
            kv_head_inter[:, :, :, 1],
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    # P0-1 regression: expanded stride-0 writable Q/K/V outputs MUST be rejected
    q_exp = torch.empty((1, Hq, Dk), dtype=torch.bfloat16).expand(T, Hq, Dk)
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q_exp,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    # Expanded q_fp8_out, k_out, v_out, v_cache, and exact in-place expanded K/V MUST be rejected
    q_fp8_exp = torch.empty((1, Hq, Dk), dtype=torch.float8_e4m3fn).expand(T, Hq, Dk)
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            q_fp8_out=q_fp8_exp,
            cos_sin_cache=cs,
            positions=pos,
            q_scale=ks,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    k_exp = torch.empty((1, Hkv, Dk), dtype=torch.bfloat16).expand(T, Hkv, Dk)
    v_exp = torch.empty((1, Hkv, Dv), dtype=torch.bfloat16).expand(T, Hkv, Dv)
    for extra_kw in (
        {"k_out": k_exp},
        {"v_out": v_exp},
    ):
        with pytest.raises(ValueError, match="internally non-overlapping"):
            launch_fused_rope_fp8_kv_write(
                q,
                k,
                v,
                k_cache,
                v_cache,
                slot,
                q_out=q,
                cos_sin_cache=cs,
                positions=pos,
                k_scale=ks,
                v_scale=vs,
                rotary_dim=64,
                **extra_kw,
            )
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q,
            k_exp,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            k_out=k_exp,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v_exp,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            v_out=v_exp,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    vc_exp = torch.empty((1, B, Hkv, Dv), dtype=torch.uint8).expand(P, B, Hkv, Dv)
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            vc_exp,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    # Internally overlapping exact in-place q_out == q_exp MUST ALSO be rejected
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q_exp,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q_exp,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )
    # Expanded page, slot, and head cache dims MUST be rejected
    for exp_cache in (
        torch.empty((1, B, Hkv, Dk), dtype=torch.uint8).expand(P, B, Hkv, Dk),
        torch.empty((P, 1, Hkv, Dk), dtype=torch.uint8).expand(P, B, Hkv, Dk),
        torch.empty((P, B, 1, Dk), dtype=torch.uint8).expand(P, B, Hkv, Dk),
    ):
        with pytest.raises(ValueError, match="internally non-overlapping"):
            launch_fused_rope_fp8_kv_write(
                q,
                k,
                v,
                exp_cache,
                v_cache,
                slot,
                q_out=q,
                cos_sin_cache=cs,
                positions=pos,
                k_scale=ks,
                v_scale=vs,
                rotary_dim=64,
            )
    # Aligned overlapping nonzero strides (head stride = 64 < Dk = 128) MUST be rejected
    backing = torch.empty((T * Hq * Dk * 2,), dtype=torch.bfloat16)
    q_overlap = torch.as_strided(backing, size=(T, Hq, Dk), stride=(Hq * Dk, 64, 1))
    with pytest.raises(ValueError, match="internally non-overlapping"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q_overlap,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    # Valid padded / transposed non-overlapping writable layout passes
    q_padded = torch.empty((T, Hq + 2, Dk), dtype=torch.bfloat16)[:, :Hq, :]
    kc_trans = torch.empty((B, P, Hkv, Dk), dtype=torch.uint8).transpose(0, 1)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            kc_trans,
            v_cache,
            slot,
            q_out=q_padded,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    q_bad = qkv[:, 1 : 1 + Hq, :]
    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q_bad,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    with pytest.raises(ValueError, match="must not alias"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            k_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    raw = torch.empty((T * Hq * Dk + 4,), dtype=torch.bfloat16)
    q_misaligned = raw[1 : 1 + T * Hq * Dk].view(T, Hq, Dk)
    with pytest.raises(ValueError, match="8-byte aligned"):
        launch_fused_rope_fp8_kv_write(
            q_misaligned,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=torch.empty_like(q),
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    raw_u8 = torch.empty((P * B * Hkv * Dk + 4,), dtype=torch.uint8)
    kc_misaligned = raw_u8[1 : 1 + P * B * Hkv * Dk].view(P, B, Hkv, Dk)
    with pytest.raises(ValueError, match="4-byte aligned"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            kc_misaligned,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    with pytest.raises(ValueError, match="k_scale is required"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=None,
            v_scale=vs,
            rotary_dim=64,
        )

    with pytest.raises(ValueError, match="q_scale must be None"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            q_scale=ks,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
        )

    with pytest.raises(ValueError, match="must be None when rotary_dim == 0"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=0,
        )

    with pytest.raises(ValueError, match="eps"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
            eps=-1e-6,
        )

    with pytest.raises(TypeError, match="max_tokens"):
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slot,
            q_out=q,
            cos_sin_cache=cs,
            positions=pos,
            k_scale=ks,
            v_scale=vs,
            rotary_dim=64,
            max_tokens=True,
        )


def test_pdl_ast_and_no_cross_group_moe_imports_cpu():
    src_path = Path(inspect.getsourcefile(mod))
    tree = ast.parse(src_path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("b12x.moe"), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("b12x.moe"), node.module

    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "FusedRopeFp8KvWriteKernel"
    )
    kern_fn = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    assert not any(isinstance(n, ast.Return) for n in ast.walk(kern_fn))

    def _call_names(node: ast.AST) -> list[str]:
        names: list[str] = []
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Attribute):
                    names.append(n.func.attr)
                elif isinstance(n.func, ast.Name):
                    names.append(n.func.id)
        return names

    top_stmts = kern_fn.body
    if (
        isinstance(top_stmts[0], ast.Expr)
        and isinstance(top_stmts[0].value, ast.Constant)
        and isinstance(top_stmts[0].value.value, str)
    ):
        top_stmts = top_stmts[1:]
    assert isinstance(top_stmts[0], ast.If)
    assert "griddepcontrol_wait" in _call_names(top_stmts[0])
    assert isinstance(top_stmts[-1], ast.If)
    exit_calls = _call_names(top_stmts[-1])
    assert "sync_threads" in exit_calls
    assert "griddepcontrol_launch_dependents" in exit_calls
    assert exit_calls.index("sync_threads") < exit_calls.index(
        "griddepcontrol_launch_dependents"
    )


def test_program_cache_registration_and_deferred_guard_cpu():
    caches = [cache for cache, _, _ in _MAPPING_CACHES]
    assert any(entry is mod._KERNEL_CACHE for entry in caches)
    assert any(entry is mod._EXEC_CACHE for entry in caches)

    class _FakeDeferred(DeferredCuTeKernel):
        def __init__(self, resolved: bool):
            self._resolved = object() if resolved else None

    assert mod._is_unresolved_deferred_kernel(_FakeDeferred(False)) is True
    assert mod._is_unresolved_deferred_kernel(_FakeDeferred(True)) is False
    assert mod._is_unresolved_deferred_kernel(object()) is False


def test_offline_sm120_compile_exec_cache_and_plan_compilations_cpu():
    clear_fused_rope_fp8_kv_write_cache()
    base_kw = dict(
        num_q_heads=16,
        num_kv_heads=4,
        head_dim_k=128,
        head_dim_v=128,
        page_size=64,
        rotary_dim=64,
        rope_style="neox",
        kv_dtype="float8_e4m3fn",
        has_q_norm=True,
        has_k_norm=True,
        has_v_norm=False,
        q_norm_weight_dtype="bfloat16",
        k_norm_weight_dtype="float32",
        emit_q_bf16=True,
        emit_q_fp8=True,
        emit_k_bf16=False,
        emit_v_bf16=False,
        positions_i64=True,
        slot_mapping_i64=True,
        use_pdl=True,
        device_ordinal=0,
    )

    # Device-independent offline SM120 compile (works on CPU-only, A100/H100, and SM120 hosts)
    with (
        mock.patch.object(mod, "_check_blackwell_capability"),
        mock.patch.object(torch.cuda, "is_available", return_value=False),
    ):
        b0 = compile_fused_rope_fp8_kv_write(max_tokens=1, **base_kw)
        b1 = compile_fused_rope_fp8_kv_write(max_tokens=17, **base_kw)
        b2 = compile_fused_rope_fp8_kv_write(max_tokens=4096, **base_kw)
        assert len(b0.programs) == 1
        assert b0._kernels[0] is b1._kernels[0] is b2._kernels[0]
        assert b0.max_tokens == 1 and b1.max_tokens == 17 and b2.max_tokens == 4096
        assert len(mod._EXEC_CACHE) == 1
        assert len(mod._KERNEL_CACHE) == 3

        with plan_compilations() as plan:
            b1_warm = compile_fused_rope_fp8_kv_write(max_tokens=17, **base_kw)
        assert b1_warm is b1
        assert len(plan) >= 1
        assert program_keys(b1)[0] in set(program_keys(b1_warm))

        clear_fused_rope_fp8_kv_write_cache()
        snap = program_cache_snapshot()
        with retain_compiled_programs():
            b_ret = compile_fused_rope_fp8_kv_write(max_tokens=17, **base_kw)
            owned = set(program_keys(b_ret))
            assert len(owned) == 1
            assert discard_added_programs(snap, owned=owned, keep=()) == 0
            assert len(mod._KERNEL_CACHE) == 1
        evicted = discard_added_programs(snap, owned=owned, keep=())
        assert evicted >= 1
        assert len(mod._KERNEL_CACHE) == 0
        assert len(mod._EXEC_CACHE) == 0

        clear_fused_rope_fp8_kv_write_cache()
        for extra in (
            dict(
                head_dim_k=64,
                head_dim_v=256,
                rotary_dim=62,
                rope_style="interleaved",
                kv_dtype="bfloat16",
                has_q_norm=False,
                has_k_norm=True,
                has_v_norm=True,
                emit_q_fp8=False,
                positions_i64=False,
                slot_mapping_i64=False,
                use_pdl=False,
            ),
            dict(
                head_dim_k=256,
                head_dim_v=64,
                rotary_dim=0,
                rope_style="neox",
                kv_dtype="float8_e4m3fn",
                has_q_norm=False,
                has_k_norm=False,
                has_v_norm=False,
                emit_q_bf16=False,
                emit_q_fp8=True,
                emit_k_bf16=True,
                emit_v_bf16=True,
                use_pdl=True,
            ),
            dict(
                head_dim_k=256,
                head_dim_v=256,
                rotary_dim=64,
                rope_style="neox",
                kv_dtype="float8_e4m3fn",
                has_q_norm=True,
                has_k_norm=True,
                has_v_norm=True,
                q_norm_weight_dtype="float32",
                k_norm_weight_dtype="bfloat16",
                emit_q_bf16=True,
                emit_q_fp8=True,
                use_pdl=True,
            ),
        ):
            kw = dict(base_kw)
            kw.update(extra)
            b = compile_fused_rope_fp8_kv_write(max_tokens=8, **kw)
            assert len(b.programs) == 1


def test_fp64_norm_cache_and_launch_mismatch_cpu():
    clear_fused_rope_fp8_kv_write_cache()
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        mock.patch.object(mod, "b12x_compile", wraps=mod.b12x_compile) as compiler,
    ):
        bundles = [
            compile_fused_rope_fp8_kv_write(
                max_tokens=4,
                num_q_heads=1,
                num_kv_heads=1,
                head_dim_k=64,
                rotary_dim=0,
                kv_dtype="bfloat16",
                has_v_norm=True,
                fp64_norm=fp64_norm,
                device_ordinal=0,
            )
            for fp64_norm in (False, True)
        ]
    assert len(mod._EXEC_CACHE) == 2
    assert program_keys(bundles[0]) != program_keys(bundles[1])
    spec32, spec64 = (call.kwargs["compile_spec"] for call in compiler.call_args_list)
    assert spec32.hash_key != spec64.hash_key

    q, k, v = torch.empty((3, 4, 1, 64), dtype=torch.bfloat16)
    kc, vc = torch.empty((2, 1, 16, 1, 64), dtype=torch.bfloat16)
    slots = torch.arange(4)
    weight = torch.ones(64, dtype=torch.bfloat16)
    for compiled_fp64, bundle in zip((False, True), bundles):
        # Only a matching specialization should reach the device check.
        for fp64_norm, error in (
            (compiled_fp64, "requires CUDA tensors"),
            (not compiled_fp64, "compiled bundle specialization does not match"),
        ):
            with pytest.raises(ValueError, match=error):
                launch_fused_rope_fp8_kv_write(
                    q,
                    k,
                    v,
                    kc,
                    vc,
                    slots,
                    q_out=q,
                    q_norm_weight=weight,
                    k_norm_weight=weight,
                    v_norm=True,
                    fp64_norm=fp64_norm,
                    compiled=bundle,
                )
    clear_fused_rope_fp8_kv_write_cache()


def test_cold_plan_compilations_does_not_poison_caches_cpu():
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey

    clear_fused_rope_fp8_kv_write_cache()
    base_kw = dict(
        num_q_heads=16,
        num_kv_heads=4,
        head_dim_k=128,
        head_dim_v=128,
        page_size=16,
        rotary_dim=64,
        rope_style="neox",
        kv_dtype="float8_e4m3fn",
        has_q_norm=True,
        has_k_norm=True,
        has_v_norm=False,
        emit_q_bf16=True,
        emit_q_fp8=True,
        use_pdl=True,
        device_ordinal=0,
    )
    prog_key = ProgramKey("cute", "3" * 64, "attention.fused_rope_fp8_kv_write")
    deferred = DeferredCuTeKernel(prog_key, ("cold-plan-382",))
    real_compiled = type("_Live", (), {"__b12x_programs__": (prog_key,)})()
    calls = {"n": 0}

    def _fake_compile(*_args, **_kwargs):
        calls["n"] += 1
        return deferred if calls["n"] == 1 else real_compiled

    with (
        mock.patch.object(mod, "_check_blackwell_capability"),
        mock.patch.object(mod, "b12x_compile", side_effect=_fake_compile),
        mock.patch.object(torch.cuda, "is_available", return_value=False),
    ):
        with plan_compilations() as plan:
            planned = compile_fused_rope_fp8_kv_write(max_tokens=16, **base_kw)
        assert len(plan) >= 1
        assert mod._is_unresolved_deferred_kernel(planned._kernels[0]) is True
        assert len(mod._EXEC_CACHE) == 0
        assert len(mod._KERNEL_CACHE) == 0

        live = compile_fused_rope_fp8_kv_write(max_tokens=16, **base_kw)
        assert live._kernels[0] is real_compiled
        assert mod._is_unresolved_deferred_kernel(live._kernels[0]) is False
        assert len(mod._EXEC_CACHE) == 1
        assert len(mod._KERNEL_CACHE) == 1


def test_max_tokens_none_reuses_single_kernel_cache_entry_cpu():
    clear_fused_rope_fp8_kv_write_cache()
    called_max_tokens: list[int] = []
    real_compile = mod.compile_fused_rope_fp8_kv_write

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return torch.Tensor._make_subclass(_FakeCudaTensor, t)

    def _spy_compile(*, max_tokens: int, **kw):
        called_max_tokens.append(max_tokens)
        return real_compile(max_tokens=max_tokens, **kw)

    class _NullCtx:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    with (
        mock.patch.object(mod, "_check_blackwell_capability"),
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        mock.patch.object(
            mod, "compile_fused_rope_fp8_kv_write", side_effect=_spy_compile
        ),
        mock.patch.object(mod, "run_compiled"),
        mock.patch.object(mod, "current_cuda_stream", return_value=0),
        mock.patch.object(torch.cuda, "device", return_value=_NullCtx()),
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
    ):
        for t in (1, 7, 33, 128):
            q = _as_fake_cuda(torch.empty((t, 16, 128), dtype=torch.bfloat16))
            k = _as_fake_cuda(torch.empty((t, 4, 128), dtype=torch.bfloat16))
            v = _as_fake_cuda(torch.empty((t, 4, 128), dtype=torch.bfloat16))
            q_out = _as_fake_cuda(torch.empty((t, 16, 128), dtype=torch.bfloat16))
            kc = _as_fake_cuda(torch.empty((4, 64, 4, 128), dtype=torch.bfloat16))
            vc = _as_fake_cuda(torch.empty((4, 64, 4, 128), dtype=torch.bfloat16))
            slots = _as_fake_cuda(torch.arange(t, dtype=torch.int64))
            launch_fused_rope_fp8_kv_write(
                q,
                k,
                v,
                kc,
                vc,
                slots,
                q_out=q_out,
                rotary_dim=0,
                max_tokens=None,
            )

    assert called_max_tokens == [mod.FUSED_ROPE_FP8_KV_MAX_TOKENS] * 4
    assert len(mod._KERNEL_CACHE) == 1
    assert len(mod._EXEC_CACHE) == 1
    clear_fused_rope_fp8_kv_write_cache()


# =============================================================================
# SM120 GPU Parity, Bit-Exact FP8, Edge-Case, PDL, and CUDA Graph Tests
# =============================================================================


@pytest.mark.parametrize(
    "dk,dv,rotary_dim,rope_style,kv_dtype,v_norm",
    [
        (64, 64, 64, "neox", "float8_e4m3fn", False),
        (64, 128, 32, "neox", "float8_e4m3fn", True),
        (64, 256, 62, "interleaved", "bfloat16", False),
        (128, 64, 64, "neox", "float8_e4m3fn", False),
        (128, 128, 64, "neox", "float8_e4m3fn", False),
        (128, 128, 128, "neox", "float8_e4m3fn", False),
        (128, 128, 128, "interleaved", "float8_e4m3fn", False),
        (128, 256, 126, "interleaved", "float8_e4m3fn", True),
        (256, 64, 0, "neox", "float8_e4m3fn", False),
        (256, 128, 128, "neox", "bfloat16", False),
        (256, 256, 64, "neox", "float8_e4m3fn", True),
    ],
)
def test_all_9_head_dim_pairs_and_dual_oracle_gpu(
    dk, dv, rotary_dim, rope_style, kv_dtype, v_norm
):
    device = _require_sm120()
    torch.manual_seed(100 + dk * 7 + dv + rotary_dim)
    T, Hq, Hkv, P, B = 13, 8, 4, 3, 16
    eps = 1e-6
    weight_offset = 1.0 if v_norm else 0.0

    q = (
        torch.randn((T, Hq, dk), device=device, dtype=torch.bfloat16) * 1.5
    ).contiguous()
    k = (
        torch.randn((T, Hkv, dk), device=device, dtype=torch.bfloat16) * 1.5
    ).contiguous()
    v = (
        torch.randn((T, Hkv, dv), device=device, dtype=torch.bfloat16) * 1.5
    ).contiguous()
    qw = torch.randn((dk,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((dk,), device=device, dtype=torch.float32)

    cache_torch_dtype = (
        torch.float8_e4m3fn if kv_dtype == "float8_e4m3fn" else torch.bfloat16
    )
    k_cache_init = torch.full(
        (P, B, Hkv, dk), 0.25, device=device, dtype=cache_torch_dtype
    )
    v_cache_init = torch.full(
        (P, B, Hkv, dv), -0.5, device=device, dtype=cache_torch_dtype
    )
    k_cache = k_cache_init.clone()
    v_cache = v_cache_init.clone()

    slots = torch.tensor(
        [0, 5, -1, 17, 47, 48, 3, 19, 31, 46, 2, 15, 29],
        device=device,
        dtype=torch.int64,
    )
    cs = _make_cos_sin_cache(64, rotary_dim, device) if rotary_dim > 0 else None
    pos = (
        torch.tensor(
            [0, 7, 13, 63, 64, -1, 5, 12, 33, 62, 1, 2, 3],
            device=device,
            dtype=torch.int64,
        )
        if rotary_dim > 0
        else None
    )
    q_scale = torch.tensor([0.37], device=device, dtype=torch.float32)
    k_scale = (
        torch.tensor([0.41], device=device, dtype=torch.float32)
        if kv_dtype == "float8_e4m3fn"
        else None
    )
    v_scale = (
        torch.tensor([0.29], device=device, dtype=torch.float32)
        if kv_dtype == "float8_e4m3fn"
        else None
    )

    q_out = torch.full_like(q, float("nan"))
    q_fp8_out = torch.empty((T, Hq, dk), device=device, dtype=torch.float8_e4m3fn)
    k_out = torch.full_like(k, float("nan"))
    v_out = torch.full_like(v, float("nan"))

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        q_fp8_out=q_fp8_out,
        k_out=k_out,
        v_out=v_out,
        q_norm_weight=qw,
        k_norm_weight=kw,
        v_norm=v_norm,
        cos_sin_cache=cs,
        positions=pos,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        rotary_dim=rotary_dim,
        rope_style=rope_style,
        eps=eps,
        weight_offset=weight_offset,
        use_pdl=True,
    )

    q_ref = _ref_transform_heads_bf16(
        q,
        weight=qw,
        has_norm=True,
        eps=eps,
        weight_offset=weight_offset,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=rotary_dim,
        rope_style=rope_style,
    )
    k_ref = _ref_transform_heads_bf16(
        k,
        weight=kw,
        has_norm=True,
        eps=eps,
        weight_offset=weight_offset,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=rotary_dim,
        rope_style=rope_style,
    )
    v_ref = _ref_transform_heads_bf16(
        v,
        weight=None,
        has_norm=v_norm,
        eps=eps,
        weight_offset=0.0,
        cos_sin_cache=None,
        positions=None,
        rotary_dim=0,
        rope_style="neox",
    )

    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(v_out, v_ref, rtol=1e-2, atol=2e-2)

    q_fp8_ref = _run_static_fp8_q_oracle(q_out, q_scale)
    assert torch.equal(q_fp8_out.view(torch.uint8), q_fp8_ref.view(torch.uint8))

    kc_ref, vc_ref = _run_staged_kv_write_oracle(
        key_bf16=k_out,
        value_bf16=v_out,
        k_cache_init=k_cache_init,
        v_cache_init=v_cache_init,
        slot_mapping=slots,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    assert torch.equal(k_cache.view(torch.uint8), kc_ref.view(torch.uint8))
    assert torch.equal(v_cache.view(torch.uint8), vc_ref.view(torch.uint8))


def test_fp64_norm_oracle_and_fp32_agreement_gpu():
    device = _require_sm120()
    qkv = torch.arange(3 * 4 * 64, device=device).to(torch.bfloat16)
    q, k, v = qkv.view(3, 4, 1, 64)
    q[1].zero_()
    q[2, 0, 0] = float("nan")
    # Squaring this head overflows FP32, so an ignored FP64 opt-in cannot pass.
    q[3].fill_(2.0**64)
    weight = torch.linspace(0.5, 1.5, 64, device=device, dtype=torch.bfloat16)
    slots = torch.arange(4, device=device)

    def run(fp64_norm):
        q_out = torch.empty_like(q)
        kc, vc = torch.empty((2, 1, 16, 1, 64), device=device, dtype=torch.bfloat16)
        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            kc,
            vc,
            slots,
            q_out=q_out,
            q_norm_weight=weight,
            k_norm_weight=weight,
            v_norm=True,
            eps=0.0,
            fp64_norm=fp64_norm,
        )
        return q_out, kc[0, :4], vc[0, :4]

    fp32 = run(False)
    fp64 = run(True)
    for x, w, out32, out64 in zip((q, k, v), (weight, weight, None), fp32, fp64):
        ref = _ref_rmsnorm_f64(x, w, eps=0.0, weight_offset=0.0).to(torch.bfloat16)
        torch.testing.assert_close(out64, ref, rtol=0, atol=0, equal_nan=True)
        n = 3 if x is q else 4
        torch.testing.assert_close(
            out32[:n], out64[:n], rtol=1e-2, atol=0, equal_nan=True
        )


def test_discriminating_fp8_q_mul_inv_vs_kv_div_scale_gpu():
    """Verify Q FP8 uses x*(1/scale) (0x3D) while K/V FP8 uses x/scale (0x3C) on x=10.9375, scale=7.0."""
    device = _require_sm120()
    T, Hq, Hkv, D = 2, 2, 2, 128
    # Deterministic IEEE-754 witness: x = 10.9375 (exact BF16), scale = 7.0.
    # Direct division: 10.9375f / 7.0f == 1.5625f -> E4M3 1.5 (0x3C).
    # Reciprocal mul:  10.9375f * (1.0f / 7.0f) == 1.5625001192092896f -> E4M3 1.625 (0x3D).
    scale = torch.tensor([7.0], device=device, dtype=torch.float32)
    q = torch.full((T, Hq, D), 10.9375, device=device, dtype=torch.bfloat16)
    k = torch.full((T, Hkv, D), 10.9375, device=device, dtype=torch.bfloat16)
    v = torch.full((T, Hkv, D), 10.9375, device=device, dtype=torch.bfloat16)
    k_cache_init = torch.zeros(
        (1, 16, Hkv, D), device=device, dtype=torch.float8_e4m3fn
    )
    v_cache_init = torch.zeros(
        (1, 16, Hkv, D), device=device, dtype=torch.float8_e4m3fn
    )
    k_cache = k_cache_init.clone()
    v_cache = v_cache_init.clone()
    slots = torch.tensor([0, 1], device=device, dtype=torch.int64)
    q_fp8_out = torch.empty((T, Hq, D), device=device, dtype=torch.float8_e4m3fn)

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=None,
        q_fp8_out=q_fp8_out,
        q_norm_weight=None,
        k_norm_weight=None,
        v_norm=False,
        cos_sin_cache=None,
        positions=None,
        q_scale=scale,
        k_scale=scale,
        v_scale=scale,
        rotary_dim=0,
    )

    assert (q_fp8_out.view(torch.uint8) == 0x3D).all()
    assert (k_cache[0, :T].view(torch.uint8) == 0x3C).all()
    assert (v_cache[0, :T].view(torch.uint8) == 0x3C).all()

    q_fp8_ref = _run_static_fp8_q_oracle(q, scale)
    kc_ref, vc_ref = _run_staged_kv_write_oracle(
        key_bf16=k,
        value_bf16=v,
        k_cache_init=k_cache_init,
        v_cache_init=v_cache_init,
        slot_mapping=slots,
        k_scale=scale,
        v_scale=scale,
    )
    assert torch.equal(q_fp8_out.view(torch.uint8), q_fp8_ref.view(torch.uint8))
    assert torch.equal(k_cache.view(torch.uint8), kc_ref.view(torch.uint8))
    assert torch.equal(v_cache.view(torch.uint8), vc_ref.view(torch.uint8))


@pytest.mark.parametrize("rope_style", ["neox", "interleaved"])
def test_rope_exact_noncontracted_cancellation_gpu(rope_style):
    """Verify explicit non-contracted mul.rn.f32/sub.rn.f32 yields exact 0.0 on x0==x1, cos==sin."""
    device = _require_sm120()
    T, Hq, Hkv, D, R = 2, 2, 2, 128, 64
    q = torch.full((T, Hq, D), 1.5, device=device, dtype=torch.bfloat16)
    k = torch.full((T, Hkv, D), 1.5, device=device, dtype=torch.bfloat16)
    v = torch.full((T, Hkv, D), 1.5, device=device, dtype=torch.bfloat16)
    val = math.sqrt(0.5)
    cs = torch.full((4, R), val, device=device, dtype=torch.float32)
    pos = torch.tensor([0, 1], device=device, dtype=torch.int64)
    slots = torch.tensor([0, 1], device=device, dtype=torch.int64)
    k_cache = torch.zeros((1, 8, Hkv, D), device=device, dtype=torch.bfloat16)
    v_cache = torch.zeros((1, 8, Hkv, D), device=device, dtype=torch.bfloat16)
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        k_out=k_out,
        q_norm_weight=None,
        k_norm_weight=None,
        v_norm=False,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=R,
        rope_style=rope_style,
    )

    if rope_style == "neox":
        assert (q_out[..., : R // 2] == 0.0).all()
        assert (k_out[..., : R // 2] == 0.0).all()
    else:
        assert (q_out[..., :R:2] == 0.0).all()
        assert (k_out[..., :R:2] == 0.0).all()


def test_bit_preserving_bf16_passthrough_neg_zero_and_nan_payloads_gpu():
    """When norm=False and rotary_dim=0, BF16 writes preserve -0.0 and NaN bit patterns."""
    device = _require_sm120()
    T, Hq, Hkv, D = 2, 2, 2, 128
    pattern = torch.tensor(
        [0x0000, 0x8000, 0x7FC3, 0xFFD5, 0x0001, 0x8001, 0x7F80, 0xFF80],
        dtype=torch.int32,
        device=device,
    ).to(torch.uint16)
    row = pattern.repeat(D // pattern.numel())
    q = row.view(1, 1, D).expand(T, Hq, D).contiguous().view(torch.bfloat16)
    k = row.view(1, 1, D).expand(T, Hkv, D).contiguous().view(torch.bfloat16)
    v = row.view(1, 1, D).expand(T, Hkv, D).contiguous().view(torch.bfloat16)
    k_cache = torch.zeros((1, 8, Hkv, D), device=device, dtype=torch.bfloat16)
    v_cache = torch.zeros((1, 8, Hkv, D), device=device, dtype=torch.bfloat16)
    q_out = torch.zeros_like(q)
    k_out = torch.zeros_like(k)
    v_out = torch.zeros_like(v)
    slots = torch.tensor([2, 5], device=device, dtype=torch.int32)

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        k_out=k_out,
        v_out=v_out,
        q_norm_weight=None,
        k_norm_weight=None,
        v_norm=False,
        rotary_dim=0,
    )

    assert torch.equal(q_out.view(torch.uint16), q.view(torch.uint16))
    assert torch.equal(k_out.view(torch.uint16), k.view(torch.uint16))
    assert torch.equal(v_out.view(torch.uint16), v.view(torch.uint16))
    assert torch.equal(k_cache[0, 2].view(torch.uint16), k[0].view(torch.uint16))
    assert torch.equal(v_cache[0, 5].view(torch.uint16), v[1].view(torch.uint16))


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_independent_invalid_positions_and_slots_plus_zero_eps_gpu(idx_dtype):
    """Invalid positions skip RoPE only; invalid slots skip KV cache write only; zero input + eps=0 -> 0.0."""
    device = _require_sm120()
    T, Hq, Hkv, D, P, B, max_pos = 8, 4, 2, 128, 2, 8, 10
    cap = P * B
    min_val = -(1 << 31) if idx_dtype == torch.int32 else -(1 << 63)
    max_val = (1 << 31) - 1 if idx_dtype == torch.int32 else (1 << 63) - 1

    torch.manual_seed(42)
    q = torch.randn((T, Hq, D), device=device, dtype=torch.bfloat16)
    k = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    v = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    q[7].zero_()
    k[7].zero_()
    v[7].zero_()

    qw = torch.ones((D,), device=device, dtype=torch.bfloat16)
    kw = torch.ones((D,), device=device, dtype=torch.bfloat16)
    cs = _make_cos_sin_cache(max_pos, 64, device)

    positions = torch.tensor(
        [-1, min_val, max_pos, max_pos + 1, max_val, 3, 9, 0],
        device=device,
        dtype=idx_dtype,
    )
    slots = torch.tensor(
        [0, 1, 2, 3, -1, min_val, cap, max_val],
        device=device,
        dtype=idx_dtype,
    )
    k_cache_init = torch.full(
        (P, B, Hkv, D), 1.5, device=device, dtype=torch.float8_e4m3fn
    )
    v_cache_init = torch.full(
        (P, B, Hkv, D), -1.5, device=device, dtype=torch.float8_e4m3fn
    )
    k_cache = k_cache_init.clone()
    v_cache = v_cache_init.clone()
    k_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    v_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    v_out = torch.empty_like(v)

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        k_out=k_out,
        v_out=v_out,
        q_norm_weight=qw,
        k_norm_weight=kw,
        v_norm=True,
        cos_sin_cache=cs,
        positions=positions,
        k_scale=k_scale,
        v_scale=v_scale,
        rotary_dim=64,
        eps=0.0,
    )

    assert torch.isfinite(q_out).all()
    assert torch.isfinite(k_out).all()
    assert torch.isfinite(v_out).all()
    assert (q_out[7] == 0).all()
    assert (k_out[7] == 0).all()
    assert (v_out[7] == 0).all()

    q_ref = _ref_transform_heads_bf16(
        q,
        weight=qw,
        has_norm=True,
        eps=0.0,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=positions,
        rotary_dim=64,
        rope_style="neox",
    )
    k_ref = _ref_transform_heads_bf16(
        k,
        weight=kw,
        has_norm=True,
        eps=0.0,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=positions,
        rotary_dim=64,
        rope_style="neox",
    )
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-2, atol=2e-2)

    kc_ref, vc_ref = _run_staged_kv_write_oracle(
        key_bf16=k_out,
        value_bf16=v_out,
        k_cache_init=k_cache_init,
        v_cache_init=v_cache_init,
        slot_mapping=slots,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    assert torch.equal(k_cache.view(torch.uint8), kc_ref.view(torch.uint8))
    assert torch.equal(v_cache.view(torch.uint8), vc_ref.view(torch.uint8))


@pytest.mark.parametrize("kv_dtype", ["float8_e4m3fn", "bfloat16"])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_empty_kv_cache_and_empty_cos_sin_table_gpu(kv_dtype, idx_dtype):
    """Verify num_pages==0 and max_pos==0 (with R>0) execute safely and still apply normalization."""
    device = _require_sm120()
    torch.manual_seed(314)
    T, Hq, Hkv, D, B, R = 4, 4, 2, 128, 16, 64
    q = torch.randn((T, Hq, D), device=device, dtype=torch.bfloat16)
    k = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    v = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    qw = torch.randn((D,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((D,), device=device, dtype=torch.bfloat16)
    cache_dtype = torch.float8_e4m3fn if kv_dtype == "float8_e4m3fn" else torch.bfloat16
    k_cache = torch.empty((0, B, Hkv, D), device=device, dtype=cache_dtype)
    v_cache = torch.empty((0, B, Hkv, D), device=device, dtype=cache_dtype)
    cs_empty = torch.empty((0, R), device=device, dtype=torch.float32)
    pos = torch.arange(T, device=device, dtype=idx_dtype)
    slots = torch.arange(T, device=device, dtype=idx_dtype)
    k_scale = (
        torch.tensor([0.5], device=device, dtype=torch.float32)
        if kv_dtype == "float8_e4m3fn"
        else None
    )
    v_scale = (
        torch.tensor([0.5], device=device, dtype=torch.float32)
        if kv_dtype == "float8_e4m3fn"
        else None
    )
    q_out = torch.full_like(q, float("nan"))
    k_out = torch.full_like(k, float("nan"))
    v_out = torch.full_like(v, float("nan"))

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        k_out=k_out,
        v_out=v_out,
        q_norm_weight=qw,
        k_norm_weight=kw,
        v_norm=True,
        cos_sin_cache=cs_empty,
        positions=pos,
        k_scale=k_scale,
        v_scale=v_scale,
        rotary_dim=R,
    )

    q_ref = _ref_transform_heads_bf16(
        q,
        weight=qw,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs_empty,
        positions=pos,
        rotary_dim=R,
        rope_style="neox",
    )
    k_ref = _ref_transform_heads_bf16(
        k,
        weight=kw,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs_empty,
        positions=pos,
        rotary_dim=R,
        rope_style="neox",
    )
    v_ref = _ref_transform_heads_bf16(
        v,
        weight=None,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=None,
        positions=None,
        rotary_dim=0,
        rope_style="neox",
    )
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(v_out, v_ref, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("layout", ["page_inter", "slot_inter", "head_inter"])
def test_fused_qkv_inplace_and_hybrid_rank4_kv_cache_gpu(layout):
    """Fused QKV strided slices + exact in-place Q/K/V + all 3 hybrid rank-4 KV cache layouts."""
    device = _require_sm120()
    torch.manual_seed(77)
    T, Hq, Hkv, D, P, B = 9, 16, 4, 128, 3, 16
    qkv = torch.randn((T, Hq + 2 * Hkv, D), device=device, dtype=torch.bfloat16)
    q_orig = qkv[:, :Hq, :].clone()
    k_orig = qkv[:, Hq : Hq + Hkv, :].clone()
    v_orig = qkv[:, Hq + Hkv :, :].clone()

    q = qkv[:, :Hq, :]
    k = qkv[:, Hq : Hq + Hkv, :]
    v = qkv[:, Hq + Hkv :, :]

    if layout == "page_inter":
        kv_pool = torch.zeros(
            (P, 2, B, Hkv, D), device=device, dtype=torch.float8_e4m3fn
        )
        k_cache, v_cache = kv_pool[:, 0], kv_pool[:, 1]
    elif layout == "slot_inter":
        kv_pool = torch.zeros(
            (P, B, 2, Hkv, D), device=device, dtype=torch.float8_e4m3fn
        )
        k_cache, v_cache = kv_pool[:, :, 0], kv_pool[:, :, 1]
    else:
        kv_pool = torch.zeros(
            (P, B, Hkv, 2, D), device=device, dtype=torch.float8_e4m3fn
        )
        k_cache, v_cache = kv_pool[:, :, :, 0], kv_pool[:, :, :, 1]
    kc_init = k_cache.clone()
    vc_init = v_cache.clone()

    qw = torch.randn((D,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((D,), device=device, dtype=torch.bfloat16)
    cs = _make_cos_sin_cache(64, 64, device)
    pos = torch.arange(T, device=device, dtype=torch.int64)
    slots = torch.tensor(
        [0, 3, 7, 15, 16, 22, 31, 33, 47], device=device, dtype=torch.int64
    )
    k_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    v_scale = torch.tensor([0.25], device=device, dtype=torch.float32)

    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q,
        k_out=k,
        v_out=v,
        q_norm_weight=qw,
        k_norm_weight=kw,
        v_norm=True,
        cos_sin_cache=cs,
        positions=pos,
        k_scale=k_scale,
        v_scale=v_scale,
        rotary_dim=64,
    )

    q_ref = _ref_transform_heads_bf16(
        q_orig,
        weight=qw,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=64,
        rope_style="neox",
    )
    k_ref = _ref_transform_heads_bf16(
        k_orig,
        weight=kw,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=64,
        rope_style="neox",
    )
    v_ref = _ref_transform_heads_bf16(
        v_orig,
        weight=None,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=None,
        positions=None,
        rotary_dim=0,
        rope_style="neox",
    )
    torch.testing.assert_close(q, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k, k_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(v, v_ref, rtol=1e-2, atol=2e-2)

    kc_ref, vc_ref = _run_staged_kv_write_oracle(
        key_bf16=k.contiguous(),
        value_bf16=v.contiguous(),
        k_cache_init=kc_init.contiguous(),
        v_cache_init=vc_init.contiguous(),
        slot_mapping=slots,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    assert torch.equal(k_cache.contiguous().view(torch.uint8), kc_ref.view(torch.uint8))
    assert torch.equal(v_cache.contiguous().view(torch.uint8), vc_ref.view(torch.uint8))


def test_num_tokens_zero_and_grid_stride_cap_gpu():
    """Verify T=0 no-op, >4096 CTAs grid-stride loop, and dynamic-grid T=1 bundle reuse."""
    device = _require_sm120()
    q0 = torch.empty((0, 4, 128), device=device, dtype=torch.bfloat16)
    k0 = torch.empty((0, 2, 128), device=device, dtype=torch.bfloat16)
    v0 = torch.empty((0, 2, 128), device=device, dtype=torch.bfloat16)
    q0_out = torch.empty_like(q0)
    kc = torch.full((1, 8, 2, 128), 0.5, device=device, dtype=torch.float8_e4m3fn)
    vc = torch.full((1, 8, 2, 128), -0.5, device=device, dtype=torch.float8_e4m3fn)
    kc_snap = kc.clone()
    vc_snap = vc.clone()
    launch_fused_rope_fp8_kv_write(
        q0,
        k0,
        v0,
        kc,
        vc,
        torch.empty((0,), device=device, dtype=torch.int64),
        q_out=q0_out,
        k_scale=torch.tensor([1.0], device=device),
        v_scale=torch.tensor([1.0], device=device),
        rotary_dim=0,
    )
    assert torch.equal(kc.view(torch.uint8), kc_snap.view(torch.uint8))
    assert torch.equal(vc.view(torch.uint8), vc_snap.view(torch.uint8))

    T, Hq, Hkv, D = 2048, 32, 8, 64
    P, B = 128, 16
    torch.manual_seed(99)
    q = torch.randn((T, Hq, D), device=device, dtype=torch.bfloat16)
    k = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    v = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    q_out = torch.empty_like(q)
    k_cache = torch.zeros((P, B, Hkv, D), device=device, dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros((P, B, Hkv, D), device=device, dtype=torch.float8_e4m3fn)
    slots = torch.arange(T, device=device, dtype=torch.int64)
    pos = torch.arange(T, device=device, dtype=torch.int64) % 64
    cs = _make_cos_sin_cache(64, 64, device)
    ks = torch.tensor([0.5], device=device, dtype=torch.float32)
    vs = torch.tensor([0.5], device=device, dtype=torch.float32)

    bundle = compile_fused_rope_fp8_kv_write(
        max_tokens=T,
        num_q_heads=Hq,
        num_kv_heads=Hkv,
        head_dim_k=D,
        head_dim_v=D,
        page_size=B,
        rotary_dim=64,
        has_q_norm=False,
        has_k_norm=False,
        device_ordinal=device.index,
    )
    launch_fused_rope_fp8_kv_write(
        q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        cos_sin_cache=cs,
        positions=pos,
        k_scale=ks,
        v_scale=vs,
        rotary_dim=64,
        compiled=bundle,
    )
    q_ref = _ref_transform_heads_bf16(
        q,
        weight=None,
        has_norm=False,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=64,
        rope_style="neox",
    )
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=2e-2)
    k_ref_tail = _ref_transform_heads_bf16(
        k[-1:],
        weight=None,
        has_norm=False,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=pos[-1:],
        rotary_dim=64,
        rope_style="neox",
    )
    k_tail_fp8 = (k_ref_tail.to(torch.float32) / ks[0]).to(torch.float8_e4m3fn)
    assert torch.equal(
        k_cache[P - 1, B - 1].view(torch.uint8), k_tail_fp8[0].view(torch.uint8)
    )

    q1_out = torch.empty_like(q[:1])
    k_cache.zero_()
    v_cache.zero_()
    launch_fused_rope_fp8_kv_write(
        q[:1],
        k[:1],
        v[:1],
        k_cache,
        v_cache,
        slots[:1],
        q_out=q1_out,
        cos_sin_cache=cs,
        positions=pos[:1],
        k_scale=ks,
        v_scale=vs,
        rotary_dim=64,
        compiled=bundle,
    )
    torch.testing.assert_close(q1_out, q_ref[:1], rtol=1e-2, atol=2e-2)


def test_pdl_producer_consumer_chain_and_cuda_graph_5_replays_gpu():
    """Test PDL producer->consumer chain, 5-replay CUDA graph (full Q + KV cache oracle), and DeferredCuTeKernel guard."""
    device = _require_sm120()
    import cuda.bindings.driver as cuda_drv
    import cutlass
    import cutlass.cute as cute
    from cutlass import Uint32
    from cutlass.cute.runtime import make_ptr

    T, Hq, Hkv, D, P, B = 6, 8, 2, 128, 3, 16
    torch.manual_seed(123)
    src_q = torch.randn((T, Hq, D), device=device, dtype=torch.bfloat16)
    dst_q = torch.zeros_like(src_q)
    scratch = torch.zeros((1,), device=device, dtype=torch.int32)
    k = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    v = torch.randn((T, Hkv, D), device=device, dtype=torch.bfloat16)
    qw = torch.randn((D,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((D,), device=device, dtype=torch.bfloat16)
    cs = _make_cos_sin_cache(64, 64, device)
    pos = torch.arange(T, device=device, dtype=torch.int64)
    slots = torch.arange(T, device=device, dtype=torch.int64)
    q_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    k_scale = torch.tensor([0.4], device=device, dtype=torch.float32)
    v_scale = torch.tensor([0.3], device=device, dtype=torch.float32)
    q_out = torch.empty_like(src_q)
    q_fp8_out = torch.empty((T, Hq, D), device=device, dtype=torch.float8_e4m3fn)
    k_out = torch.empty_like(k)
    v_out = torch.empty_like(v)
    k_cache = torch.zeros((P, B, Hkv, D), device=device, dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros((P, B, Hkv, D), device=device, dtype=torch.float8_e4m3fn)

    n_words = src_q.numel() // 2
    prod = _make_early_release_copy_producer(n_words)
    gmem = cutlass.cute.AddressSpace.gmem
    c_prod = cute.compile(
        prod,
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        make_ptr(Uint32, 16, gmem, assumed_align=4),
        cuda_drv.CUstream(0),
        options="--gpu-arch sm_120",
    )
    bundle = compile_fused_rope_fp8_kv_write(
        max_tokens=T,
        num_q_heads=Hq,
        num_kv_heads=Hkv,
        head_dim_k=D,
        head_dim_v=D,
        page_size=B,
        rotary_dim=64,
        has_q_norm=True,
        has_k_norm=True,
        emit_q_bf16=True,
        emit_q_fp8=True,
        emit_k_bf16=True,
        emit_v_bf16=True,
        use_pdl=True,
        device_ordinal=device.index,
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    c_prod(
        make_ptr(Uint32, src_q.data_ptr(), gmem, assumed_align=4),
        make_ptr(Uint32, dst_q.data_ptr(), gmem, assumed_align=4),
        make_ptr(Uint32, scratch.data_ptr(), gmem, assumed_align=4),
        stream,
    )
    launch_fused_rope_fp8_kv_write(
        dst_q,
        k,
        v,
        k_cache,
        v_cache,
        slots,
        q_out=q_out,
        q_fp8_out=q_fp8_out,
        k_out=k_out,
        v_out=v_out,
        q_norm_weight=qw,
        k_norm_weight=kw,
        cos_sin_cache=cs,
        positions=pos,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        rotary_dim=64,
        use_pdl=True,
        compiled=bundle,
    )
    q_ref = _ref_transform_heads_bf16(
        src_q,
        weight=qw,
        has_norm=True,
        eps=1e-6,
        weight_offset=0.0,
        cos_sin_cache=cs,
        positions=pos,
        rotary_dim=64,
        rope_style="neox",
    )
    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=2e-2)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch_fused_rope_fp8_kv_write(
            dst_q,
            k,
            v,
            k_cache,
            v_cache,
            slots,
            q_out=q_out,
            q_fp8_out=q_fp8_out,
            k_out=k_out,
            v_out=v_out,
            q_norm_weight=qw,
            k_norm_weight=kw,
            cos_sin_cache=cs,
            positions=pos,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            rotary_dim=64,
            use_pdl=True,
            compiled=bundle,
        )

    def _poison_and_verify_replay(graph_obj, rep_idx: int):
        dst_q.normal_(0.0, 1.0 + 0.1 * rep_idx)
        k.normal_(0.0, 1.0 + 0.1 * rep_idx)
        v.normal_(0.0, 1.0 + 0.1 * rep_idx)
        q_scale.fill_(0.25 + 0.15 * rep_idx)
        k_scale.fill_(0.30 + 0.12 * rep_idx)
        v_scale.fill_(0.20 + 0.10 * rep_idx)
        pos.copy_(
            torch.arange(rep_idx * 5, rep_idx * 5 + T, device=device, dtype=torch.int64)
        )
        slots.copy_(
            torch.arange(
                rep_idx * T, (rep_idx + 1) * T, device=device, dtype=torch.int64
            )
        )
        q_out.fill_(float("nan"))
        q_fp8_out.view(torch.uint8).fill_(0x7F)
        k_out.fill_(float("nan"))
        v_out.fill_(float("nan"))
        k_cache.view(torch.uint8).fill_(0x3C)
        v_cache.view(torch.uint8).fill_(0x3D)
        kc_init = k_cache.clone()
        vc_init = v_cache.clone()
        k_cache.view(-1, Hkv, D).view(torch.uint8)[slots] = 0x7F
        v_cache.view(-1, Hkv, D).view(torch.uint8)[slots] = 0x7F

        graph_obj.replay()
        torch.cuda.synchronize()

        q_ref_r = _ref_transform_heads_bf16(
            dst_q,
            weight=qw,
            has_norm=True,
            eps=1e-6,
            weight_offset=0.0,
            cos_sin_cache=cs,
            positions=pos,
            rotary_dim=64,
            rope_style="neox",
        )
        k_ref_r = _ref_transform_heads_bf16(
            k,
            weight=kw,
            has_norm=True,
            eps=1e-6,
            weight_offset=0.0,
            cos_sin_cache=cs,
            positions=pos,
            rotary_dim=64,
            rope_style="neox",
        )
        torch.testing.assert_close(q_out, q_ref_r, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(k_out, k_ref_r, rtol=1e-2, atol=2e-2)
        assert torch.equal(v_out.view(torch.uint16), v.view(torch.uint16))

        q_fp8_ref_r = _run_static_fp8_q_oracle(q_out, q_scale)
        assert torch.equal(q_fp8_out.view(torch.uint8), q_fp8_ref_r.view(torch.uint8))

        kc_ref_r, vc_ref_r = _run_staged_kv_write_oracle(
            key_bf16=k_out,
            value_bf16=v_out,
            k_cache_init=kc_init,
            v_cache_init=vc_init,
            slot_mapping=slots,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        assert torch.equal(k_cache.view(torch.uint8), kc_ref_r.view(torch.uint8))
        assert torch.equal(v_cache.view(torch.uint8), vc_ref_r.view(torch.uint8))

    for rep in range(5):
        _poison_and_verify_replay(g, rep)

    clear_fused_rope_fp8_kv_write_cache()
    with plan_compilations():
        deferred_bundle = compile_fused_rope_fp8_kv_write(
            max_tokens=T,
            num_q_heads=Hq,
            num_kv_heads=Hkv,
            head_dim_k=D,
            head_dim_v=D,
            page_size=B,
            rotary_dim=64,
            has_q_norm=True,
            has_k_norm=True,
            emit_q_bf16=True,
            emit_q_fp8=True,
            emit_k_bf16=True,
            emit_v_bf16=True,
            use_pdl=True,
            device_ordinal=device.index,
        )
    assert mod._is_unresolved_deferred_kernel(deferred_bundle._kernels[0])

    g_fail = torch.cuda.CUDAGraph()
    with pytest.raises(
        RuntimeError, match="DeferredCuTeKernel during CUDA graph capture"
    ):
        with torch.cuda.graph(g_fail):
            launch_fused_rope_fp8_kv_write(
                dst_q,
                k,
                v,
                k_cache,
                v_cache,
                slots,
                q_out=q_out,
                q_fp8_out=q_fp8_out,
                k_out=k_out,
                v_out=v_out,
                q_norm_weight=qw,
                k_norm_weight=kw,
                cos_sin_cache=cs,
                positions=pos,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                rotary_dim=64,
                use_pdl=True,
                compiled=deferred_bundle,
            )

    load_programs(deferred_bundle)
    assert not mod._is_unresolved_deferred_kernel(deferred_bundle._kernels[0])
    g_mat = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mat):
        launch_fused_rope_fp8_kv_write(
            dst_q,
            k,
            v,
            k_cache,
            v_cache,
            slots,
            q_out=q_out,
            q_fp8_out=q_fp8_out,
            k_out=k_out,
            v_out=v_out,
            q_norm_weight=qw,
            k_norm_weight=kw,
            cos_sin_cache=cs,
            positions=pos,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            rotary_dim=64,
            use_pdl=True,
            compiled=deferred_bundle,
        )
    _poison_and_verify_replay(g_mat, 2)

    clear_fused_rope_fp8_kv_write_cache()
    g_cold = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        with torch.cuda.graph(g_cold):
            launch_fused_rope_fp8_kv_write(
                dst_q,
                k,
                v,
                k_cache,
                v_cache,
                slots,
                q_out=q_out,
                q_fp8_out=q_fp8_out,
                k_out=k_out,
                v_out=v_out,
                q_norm_weight=qw,
                k_norm_weight=kw,
                cos_sin_cache=cs,
                positions=pos,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                rotary_dim=64,
                use_pdl=True,
            )
