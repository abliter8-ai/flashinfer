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

"""CUDA-graph benchmark: FusedRopeFp8KvWriteKernel vs shipping FlashInfer/b12x baselines."""

from __future__ import annotations

import argparse
import statistics
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from b12x.attention import paged_kv_write
from b12x.attention._fused_rope_fp8_kv_write import (
    compile_fused_rope_fp8_kv_write,
    is_supported,
    launch_fused_rope_fp8_kv_write,
)
from b12x.attention._shared import static_fp8_quant
from b12x.preparation import PreparationSession, PreparedCall
from flashinfer.norm import gemma_rmsnorm as fi_gemma_rmsnorm
from flashinfer.norm import rmsnorm as fi_rmsnorm
from flashinfer.rope import (
    apply_rope_with_cos_sin_cache_inplace as fi_apply_rope_inplace,
)
from flashinfer.rope import (
    rope_quantize_fp8_append_paged_kv_cache as fi_rope_quantize_fp8_append,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    num_q_heads: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    rotary_dim: int
    rope_style: str
    has_q_norm: bool
    has_k_norm: bool
    has_v_norm: bool
    weight_offset: float
    page_size: int = 64


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("qwen38", 32, 4, 128, 128, 64, "neox", True, True, False, 0.0),
    BenchShape("qwen4", 48, 8, 128, 128, 64, "neox", True, True, False, 0.0),
    BenchShape("gemma4", 16, 8, 256, 256, 64, "neox", True, True, True, 1.0),
    BenchShape("llama4", 32, 8, 128, 128, 128, "interleaved", True, True, False, 0.0),
    BenchShape("asym_kv", 16, 4, 256, 128, 128, "neox", True, True, False, 0.0),
)
DEFAULT_TOKENS: tuple[int, ...] = (1, 4, 16, 128, 512)


def _make_cos_sin_cache(
    max_pos: int, rotary_dim: int, device: torch.device
) -> torch.Tensor:
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, dtype=torch.float64, device=device) / half)
    )
    t = torch.arange(max_pos, dtype=torch.float64, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(torch.float32).contiguous()


def _eager_rmsnorm_f64(
    x: torch.Tensor,
    w: torch.Tensor | None,
    *,
    eps: float,
    weight_offset: float,
) -> torch.Tensor:
    """Use FP64 RMSNorm as a fixed reference for both fused precisions."""
    xf = x.to(torch.float64)
    eps_f32 = float(torch.tensor(eps, dtype=torch.float32).item())
    denom = (xf * xf).mean(dim=-1, keepdim=True) + eps_f32
    inv_rms = torch.where(denom == 0.0, 0.0, torch.rsqrt(denom))
    y = (xf * inv_rms).to(torch.float32)
    if w is not None:
        y = y * (w.to(torch.float32) + float(weight_offset)).view(1, 1, -1)
    return y


def _eager_rope_f32(
    x_f32: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    rotary_dim: int,
    rope_style: str,
) -> torch.Tensor:
    if rotary_dim == 0:
        return x_f32
    cs = cos_sin_cache.index_select(0, positions)
    half = rotary_dim // 2
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half:].unsqueeze(1)
    if rope_style == "neox":
        x1 = x_f32[..., :half]
        x2 = x_f32[..., half:rotary_dim]
        rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    else:
        xr = x_f32[..., :rotary_dim].view(x_f32.shape[0], x_f32.shape[1], half, 2)
        x0, x1 = xr[..., 0], xr[..., 1]
        rot = torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).reshape(
            x_f32.shape[0], x_f32.shape[1], rotary_dim
        )
    if rotary_dim == x_f32.shape[-1]:
        return rot
    return torch.cat([rot, x_f32[..., rotary_dim:]], dim=-1)


@contextmanager
def _prepared_paged_kv(
    *,
    shape: BenchShape,
    kv_torch_dtype: torch.dtype,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
):
    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=key.device,
            num_kv_heads=shape.num_kv_heads,
            head_dim_k=shape.head_dim_k,
            head_dim_v=shape.head_dim_v,
            page_size=shape.page_size,
            kv_dtype=kv_torch_dtype,
        )
    )
    args = dict(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    with PreparationSession(
        device=key.device,
        autotune=False,
        compile_workers=1,
        reclaim_programs=False,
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


def _logical_bytes(
    shape: BenchShape, num_tokens: int, *, kv_dtype: str, emit_q_fp8: bool
) -> int:
    kv_eb = 1 if kv_dtype == "float8_e4m3fn" else 2
    read_qkv = (
        num_tokens
        * (
            shape.num_q_heads * shape.head_dim_k
            + shape.num_kv_heads * shape.head_dim_k
            + shape.num_kv_heads * shape.head_dim_v
        )
        * 2
    )
    write_q = (
        num_tokens * shape.num_q_heads * shape.head_dim_k * (1 if emit_q_fp8 else 2)
    )
    write_kv = (
        num_tokens * shape.num_kv_heads * (shape.head_dim_k + shape.head_dim_v) * kv_eb
    )
    return read_qkv + write_q + write_kv


def _time_graph(
    graph: torch.cuda.CUDAGraph,
    flush_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        if flush_buf.numel() > 0:
            flush_buf.add_(1)
        graph.replay()
    torch.cuda.synchronize()
    times_us: list[float] = []
    for _ in range(iters):
        if flush_buf.numel() > 0:
            flush_buf.add_(1)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times_us)


def _supports_prod_rope(shape: BenchShape, *, kv_dtype: str, emit_q_fp8: bool) -> bool:
    return (
        emit_q_fp8
        and kv_dtype == "float8_e4m3fn"
        and shape.head_dim_k == shape.head_dim_v
        and shape.rotary_dim > 0
        and shape.rotary_dim % 16 == 0
        and (shape.head_dim_k - shape.rotary_dim) % 16 == 0
    )


def _run_case(
    shape: BenchShape,
    num_tokens: int,
    *,
    kv_dtype: str,
    emit_q_fp8: bool,
    fp64_norm: bool,
    warmup: int,
    iters: int,
    flush_buf: torch.Tensor,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(2025 + num_tokens)
    eps = 1e-6
    max_pos = max(4096, num_tokens * 2)
    num_pages = max(2, (num_tokens + shape.page_size - 1) // shape.page_size + 1)
    kv_torch_dtype = (
        torch.float8_e4m3fn if kv_dtype == "float8_e4m3fn" else torch.bfloat16
    )

    q = torch.randn(
        (num_tokens, shape.num_q_heads, shape.head_dim_k),
        device=device,
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        (num_tokens, shape.num_kv_heads, shape.head_dim_k),
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn(
        (num_tokens, shape.num_kv_heads, shape.head_dim_v),
        device=device,
        dtype=torch.bfloat16,
    )
    qw = (
        torch.randn((shape.head_dim_k,), device=device, dtype=torch.bfloat16)
        if shape.has_q_norm
        else None
    )
    kw = (
        torch.randn((shape.head_dim_k,), device=device, dtype=torch.bfloat16)
        if shape.has_k_norm
        else None
    )
    v_ones_w = (
        torch.ones((shape.head_dim_v,), device=device, dtype=torch.bfloat16)
        if shape.has_v_norm
        else None
    )
    cs = _make_cos_sin_cache(max_pos, shape.rotary_dim, device)
    pos = torch.arange(num_tokens, device=device, dtype=torch.int64)
    slots = torch.arange(num_tokens, device=device, dtype=torch.int64)
    q_scale = (
        torch.tensor([0.5], device=device, dtype=torch.float32) if emit_q_fp8 else None
    )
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

    q_out_fused = None if emit_q_fp8 else torch.empty_like(q)
    q_fp8_fused = (
        torch.empty(q.shape, device=device, dtype=torch.float8_e4m3fn)
        if emit_q_fp8
        else None
    )
    kc_fused = torch.zeros(
        (num_pages, shape.page_size, shape.num_kv_heads, shape.head_dim_k),
        device=device,
        dtype=kv_torch_dtype,
    )
    vc_fused = torch.zeros(
        (num_pages, shape.page_size, shape.num_kv_heads, shape.head_dim_v),
        device=device,
        dtype=kv_torch_dtype,
    )

    # Shared eager reference buffers for both fused precisions (eager_us).
    q_out_base = torch.empty_like(q)
    q_fp8_base = (
        torch.empty(q.shape, device=device, dtype=torch.float8_e4m3fn)
        if emit_q_fp8
        else None
    )
    k_tmp_base = torch.empty_like(k)
    v_tmp_base = torch.empty_like(v) if shape.has_v_norm else v
    kc_base = torch.zeros_like(kc_fused)
    vc_base = torch.zeros_like(vc_fused)

    # Shipping FlashInfer norm + RoPE (+ static_fp8_quant) + b12x paged_kv_write buffers
    q_prod = torch.empty_like(q)
    q_fp8_prod = (
        torch.empty(q.shape, device=device, dtype=torch.float8_e4m3fn)
        if emit_q_fp8
        else None
    )
    k_prod = torch.empty_like(k)
    v_prod = torch.empty_like(v) if shape.has_v_norm else v
    kc_prod = torch.zeros_like(kc_fused)
    vc_prod = torch.zeros_like(vc_fused)

    # Optional shipping FlashInfer norm + fused rope_quantize_fp8_append_paged_kv_cache
    use_prod_rope = _supports_prod_rope(shape, kv_dtype=kv_dtype, emit_q_fp8=emit_q_fp8)
    q_rope_norm = torch.empty_like(q) if use_prod_rope else None
    k_rope_norm = torch.empty_like(k) if use_prod_rope else None
    v_rope_norm = (
        (torch.empty_like(v) if shape.has_v_norm else v) if use_prod_rope else None
    )
    q_fp8_rope = (
        torch.empty(q.shape, device=device, dtype=torch.float8_e4m3fn)
        if use_prod_rope
        else None
    )
    kc_rope = torch.zeros_like(kc_fused) if use_prod_rope else None
    vc_rope = torch.zeros_like(vc_fused) if use_prod_rope else None
    kv_indices_i32 = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        if use_prod_rope
        else None
    )
    kv_indptr_i32 = (
        torch.tensor([0, num_pages], device=device, dtype=torch.int32)
        if use_prod_rope
        else None
    )
    batch_indices_i32 = (
        torch.zeros((num_tokens,), device=device, dtype=torch.int32)
        if use_prod_rope
        else None
    )
    kv_positions_i32 = slots.to(torch.int32) if use_prod_rope else None
    quant_scale_q = 1.0 / float(q_scale.item()) if q_scale is not None else 1.0
    quant_scale_kv = 1.0 / float(k_scale.item()) if k_scale is not None else 1.0

    def _run_fi_norm_qkv(q_dst: torch.Tensor, k_dst: torch.Tensor, v_dst: torch.Tensor):
        norm_fn = fi_gemma_rmsnorm if shape.weight_offset == 1.0 else fi_rmsnorm
        if shape.has_q_norm:
            assert qw is not None
            norm_fn(
                q.view(-1, shape.head_dim_k),
                qw,
                eps=eps,
                out=q_dst.view(-1, shape.head_dim_k),
                enable_pdl=True,
            )
        else:
            q_dst.copy_(q)
        if shape.has_k_norm:
            assert kw is not None
            norm_fn(
                k.view(-1, shape.head_dim_k),
                kw,
                eps=eps,
                out=k_dst.view(-1, shape.head_dim_k),
                enable_pdl=True,
            )
        else:
            k_dst.copy_(k)
        if shape.has_v_norm:
            assert v_ones_w is not None
            fi_rmsnorm(
                v.view(-1, shape.head_dim_v),
                v_ones_w,
                eps=eps,
                out=v_dst.view(-1, shape.head_dim_v),
                enable_pdl=True,
            )

    def _prod_rope_baseline():
        assert (
            q_rope_norm is not None
            and k_rope_norm is not None
            and v_rope_norm is not None
            and q_fp8_rope is not None
            and kc_rope is not None
            and vc_rope is not None
            and kv_indices_i32 is not None
            and kv_indptr_i32 is not None
            and batch_indices_i32 is not None
            and kv_positions_i32 is not None
        )
        _run_fi_norm_qkv(q_rope_norm, k_rope_norm, v_rope_norm)
        r = shape.rotary_dim
        fi_rope_quantize_fp8_append(
            q_rope=q_rope_norm[..., :r],
            k_rope=k_rope_norm[..., :r],
            q_nope=q_rope_norm[..., r:],
            k_nope=k_rope_norm[..., r:],
            v=v_rope_norm,
            cos_sin_cache=cs,
            pos_ids=pos,
            paged_kv_cache=(kc_rope, vc_rope),
            kv_indices=kv_indices_i32,
            kv_indptr=kv_indptr_i32,
            batch_indices=batch_indices_i32,
            positions=kv_positions_i32,
            is_neox=(shape.rope_style == "neox"),
            quantize_dtype=torch.float8_e4m3fn,
            quant_scale_q=quant_scale_q,
            quant_scale_kv=quant_scale_kv,
            page_size=shape.page_size,
            kv_layout="NHD",
            q_rope_out=q_fp8_rope[..., :r],
            q_nope_out=q_fp8_rope[..., r:],
            enable_pdl=True,
        )

    bundle = compile_fused_rope_fp8_kv_write(
        max_tokens=max(DEFAULT_TOKENS),
        num_q_heads=shape.num_q_heads,
        num_kv_heads=shape.num_kv_heads,
        head_dim_k=shape.head_dim_k,
        head_dim_v=shape.head_dim_v,
        page_size=shape.page_size,
        rotary_dim=shape.rotary_dim,
        rope_style=shape.rope_style,
        kv_dtype=kv_dtype,
        has_q_norm=shape.has_q_norm,
        has_k_norm=shape.has_k_norm,
        has_v_norm=shape.has_v_norm,
        q_norm_weight_dtype="bfloat16",
        k_norm_weight_dtype="bfloat16",
        emit_q_bf16=not emit_q_fp8,
        emit_q_fp8=emit_q_fp8,
        emit_k_bf16=False,
        emit_v_bf16=False,
        positions_i64=True,
        slot_mapping_i64=True,
        fp64_norm=fp64_norm,
        use_pdl=True,
        device_ordinal=device.index,
    )

    q_quant_base_binding = None
    q_quant_prod_binding = None
    q_quant_launcher = None
    if emit_q_fp8:
        assert q_fp8_base is not None and q_fp8_prod is not None and q_scale is not None
        q_quant_base_binding = static_fp8_quant.bind(
            source=q_out_base,
            output=q_fp8_base,
            scale=q_scale,
            max_numel=q_out_base.numel(),
        )
        q_quant_prod_binding = static_fp8_quant.bind(
            source=q_prod,
            output=q_fp8_prod,
            scale=q_scale,
            max_numel=q_prod.numel(),
        )
        q_quant_launcher = static_fp8_quant.resolve_static_fp8_quant_launcher(
            binding=q_quant_base_binding
        )

    # Pre-warm shipping FlashInfer norm/RoPE JIT modules before PreparationSession.freeze()
    _run_fi_norm_qkv(q_prod, k_prod, v_prod)
    fi_apply_rope_inplace(
        positions=pos,
        query=q_prod.view(num_tokens, -1),
        key=k_prod.view(num_tokens, -1),
        head_size=shape.head_dim_k,
        cos_sin_cache=cs,
        is_neox=(shape.rope_style == "neox"),
    )
    if use_prod_rope:
        _prod_rope_baseline()
    torch.cuda.synchronize()

    with _prepared_paged_kv(
        shape=shape,
        kv_torch_dtype=kv_torch_dtype,
        key=k_tmp_base,
        value=v_tmp_base,
        k_cache=kc_base,
        v_cache=vc_base,
        slot_mapping=slots,
        k_scale=k_scale,
        v_scale=v_scale,
    ) as kv_decl:

        def _staged_baseline():
            # Keep the reference at FP64 RMSNorm and FP32 RoPE regardless of fp64_norm.
            qf = (
                _eager_rmsnorm_f64(q, qw, eps=eps, weight_offset=shape.weight_offset)
                if shape.has_q_norm
                else q.to(torch.float32)
            )
            kf = (
                _eager_rmsnorm_f64(k, kw, eps=eps, weight_offset=shape.weight_offset)
                if shape.has_k_norm
                else k.to(torch.float32)
            )
            q_out_base.copy_(
                _eager_rope_f32(
                    qf,
                    cs,
                    pos,
                    rotary_dim=shape.rotary_dim,
                    rope_style=shape.rope_style,
                )
            )
            k_tmp_base.copy_(
                _eager_rope_f32(
                    kf,
                    cs,
                    pos,
                    rotary_dim=shape.rotary_dim,
                    rope_style=shape.rope_style,
                )
            )
            if shape.has_v_norm:
                v_tmp_base.copy_(
                    _eager_rmsnorm_f64(v, None, eps=eps, weight_offset=0.0)
                )
            if emit_q_fp8:
                assert q_quant_launcher is not None and q_quant_base_binding is not None
                q_quant_launcher.run(q_quant_base_binding)
            paged_kv_write.run(
                kv_decl,
                key=k_tmp_base,
                value=v_tmp_base,
                k_cache=kc_base,
                v_cache=vc_base,
                slot_mapping=slots,
                k_scale=k_scale,
                v_scale=v_scale,
            )

        def _prod_baseline():
            # Shipping SM120 baseline: FlashInfer rmsnorm/gemma_rmsnorm +
            # apply_rope_with_cos_sin_cache_inplace (+ b12x static_fp8_quant) +
            # b12x paged_kv_write.
            _run_fi_norm_qkv(q_prod, k_prod, v_prod)
            fi_apply_rope_inplace(
                positions=pos,
                query=q_prod.view(num_tokens, -1),
                key=k_prod.view(num_tokens, -1),
                head_size=shape.head_dim_k,
                cos_sin_cache=cs,
                is_neox=(shape.rope_style == "neox"),
            )
            if emit_q_fp8:
                assert q_quant_launcher is not None and q_quant_prod_binding is not None
                q_quant_launcher.run(q_quant_prod_binding)
            paged_kv_write.run(
                kv_decl,
                key=k_prod,
                value=v_prod,
                k_cache=kc_prod,
                v_cache=vc_prod,
                slot_mapping=slots,
                k_scale=k_scale,
                v_scale=v_scale,
            )

        launch_fused_rope_fp8_kv_write(
            q,
            k,
            v,
            kc_fused,
            vc_fused,
            slots,
            q_out=q_out_fused,
            q_fp8_out=q_fp8_fused,
            q_norm_weight=qw,
            k_norm_weight=kw,
            v_norm=shape.has_v_norm,
            cos_sin_cache=cs,
            positions=pos,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            rotary_dim=shape.rotary_dim,
            rope_style=shape.rope_style,
            eps=eps,
            weight_offset=shape.weight_offset,
            fp64_norm=fp64_norm,
            use_pdl=True,
            compiled=bundle,
        )
        _staged_baseline()
        _prod_baseline()
        if use_prod_rope:
            _prod_rope_baseline()
        torch.cuda.synchronize()

        g_fused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fused):
            launch_fused_rope_fp8_kv_write(
                q,
                k,
                v,
                kc_fused,
                vc_fused,
                slots,
                q_out=q_out_fused,
                q_fp8_out=q_fp8_fused,
                q_norm_weight=qw,
                k_norm_weight=kw,
                v_norm=shape.has_v_norm,
                cos_sin_cache=cs,
                positions=pos,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                rotary_dim=shape.rotary_dim,
                rope_style=shape.rope_style,
                eps=eps,
                weight_offset=shape.weight_offset,
                fp64_norm=fp64_norm,
                use_pdl=True,
                compiled=bundle,
            )

        g_base = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_base):
            _staged_baseline()

        g_prod = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_prod):
            _prod_baseline()

        g_prod_rope = None
        if use_prod_rope:
            g_prod_rope = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_prod_rope):
                _prod_rope_baseline()

        # Post-capture mutation + NaN-poison ALL live outputs + sentinel ALL unwritten slots
        q.normal_(0.0, 1.2)
        k.normal_(0.0, 1.2)
        v.normal_(0.0, 1.2)
        pos.copy_(torch.arange(7, 7 + num_tokens, device=device, dtype=torch.int64))
        slots.copy_(torch.arange(1, 1 + num_tokens, device=device, dtype=torch.int64))
        if kv_positions_i32 is not None:
            kv_positions_i32.copy_(slots.to(torch.int32))
        if q_out_fused is not None:
            q_out_fused.fill_(float("nan"))
        if q_fp8_fused is not None:
            q_fp8_fused.view(torch.uint8).fill_(0x7F)
        q_out_base.fill_(float("nan"))
        if q_fp8_base is not None:
            q_fp8_base.view(torch.uint8).fill_(0x7F)
        q_prod.fill_(float("nan"))
        if q_fp8_prod is not None:
            q_fp8_prod.view(torch.uint8).fill_(0x7F)
        if q_fp8_rope is not None:
            q_fp8_rope.view(torch.uint8).fill_(0x7F)

        cache_targets = [
            (kc_fused, 0x3C),
            (vc_fused, 0x3D),
            (kc_base, 0x3C),
            (vc_base, 0x3D),
            (kc_prod, 0x3C),
            (vc_prod, 0x3D),
        ]
        if kc_rope is not None and vc_rope is not None:
            cache_targets.extend([(kc_rope, 0x3C), (vc_rope, 0x3D)])
        for cache_t, sent in cache_targets:
            cache_t.view(torch.uint8).fill_(sent)
            flat = cache_t.view(-1, shape.num_kv_heads, cache_t.shape[-1])
            if kv_dtype == "float8_e4m3fn":
                flat.view(torch.uint8)[slots] = 0x7F
            else:
                flat[slots] = float("nan")

        g_fused.replay()
        g_base.replay()
        g_prod.replay()
        if g_prod_rope is not None:
            g_prod_rope.replay()
        torch.cuda.synchronize()

        if emit_q_fp8:
            assert (
                q_fp8_fused is not None
                and q_fp8_base is not None
                and q_fp8_prod is not None
            )
            qf_f32 = q_fp8_fused.to(torch.float32)
            qb_f32 = q_fp8_base.to(torch.float32)
            qp_f32 = q_fp8_prod.to(torch.float32)
            assert torch.isfinite(qf_f32).all(), "Non-finite q_fp8_fused"
            assert torch.isfinite(qb_f32).all(), "Non-finite q_fp8_base"
            assert torch.isfinite(qp_f32).all(), "Non-finite q_fp8_prod"
            q_max_err = (qf_f32 - qb_f32).abs().max().item()
            q_exact = (
                (q_fp8_fused.view(torch.uint8) == q_fp8_base.view(torch.uint8))
                .float()
                .mean()
                .item()
            )
            torch.testing.assert_close(qf_f32, qb_f32, rtol=1.5e-1, atol=2.5e-1)
            torch.testing.assert_close(qp_f32, qb_f32, rtol=2.5e-1, atol=5.0e-1)
            if q_fp8_rope is not None:
                qr_f32 = q_fp8_rope.to(torch.float32)
                assert torch.isfinite(qr_f32).all(), "Non-finite q_fp8_rope"
                torch.testing.assert_close(qr_f32, qb_f32, rtol=2.5e-1, atol=5.0e-1)
            assert q_exact >= 0.99, (
                f"FP8 Q parity drift: q_exact={q_exact:.6f} q_max_err={q_max_err:.4f}"
            )
        else:
            assert q_out_fused is not None
            assert torch.isfinite(q_out_fused).all(), "Non-finite q_out_fused"
            assert torch.isfinite(q_out_base).all(), "Non-finite q_out_base"
            assert torch.isfinite(q_prod).all(), "Non-finite q_prod"
            qf_f32 = q_out_fused.to(torch.float32)
            qb_f32 = q_out_base.to(torch.float32)
            qp_f32 = q_prod.to(torch.float32)
            q_max_err = (qf_f32 - qb_f32).abs().max().item()
            q_exact = (
                (q_out_fused.view(torch.uint16) == q_out_base.view(torch.uint16))
                .float()
                .mean()
                .item()
            )
            torch.testing.assert_close(qf_f32, qb_f32, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(qp_f32, qb_f32, rtol=5e-2, atol=8e-2)
            assert q_exact >= 0.99, (
                f"BF16 Q parity drift: q_exact={q_exact:.6f} q_max_err={q_max_err:.4f}"
            )

        flat_kcf = kc_fused.view(-1, shape.num_kv_heads, shape.head_dim_k)
        flat_kcb = kc_base.view(-1, shape.num_kv_heads, shape.head_dim_k)
        flat_kcp = kc_prod.view(-1, shape.num_kv_heads, shape.head_dim_k)
        flat_vcf = vc_fused.view(-1, shape.num_kv_heads, shape.head_dim_v)
        flat_vcb = vc_base.view(-1, shape.num_kv_heads, shape.head_dim_v)
        flat_vcp = vc_prod.view(-1, shape.num_kv_heads, shape.head_dim_v)

        kc_f_live = flat_kcf[slots].to(torch.float32)
        kc_b_live = flat_kcb[slots].to(torch.float32)
        kc_p_live = flat_kcp[slots].to(torch.float32)
        vc_f_live = flat_vcf[slots].to(torch.float32)
        vc_b_live = flat_vcb[slots].to(torch.float32)
        vc_p_live = flat_vcp[slots].to(torch.float32)
        assert torch.isfinite(kc_f_live).all(), "Non-finite live k_cache"
        assert torch.isfinite(kc_b_live).all(), "Non-finite live k_cache baseline"
        assert torch.isfinite(kc_p_live).all(), "Non-finite live k_cache prod"
        assert torch.isfinite(vc_f_live).all(), "Non-finite live v_cache"
        assert torch.isfinite(vc_b_live).all(), "Non-finite live v_cache baseline"
        assert torch.isfinite(vc_p_live).all(), "Non-finite live v_cache prod"

        unwritten = torch.ones(
            (num_pages * shape.page_size,), dtype=torch.bool, device=device
        )
        unwritten[slots] = False
        assert (flat_kcf[unwritten].view(torch.uint8) == 0x3C).all(), (
            "Unwritten k_cache slot clobbered"
        )
        assert (flat_vcf[unwritten].view(torch.uint8) == 0x3D).all(), (
            "Unwritten v_cache slot clobbered"
        )
        assert (flat_kcb[unwritten].view(torch.uint8) == 0x3C).all(), (
            "Unwritten baseline k_cache slot clobbered"
        )
        assert (flat_vcb[unwritten].view(torch.uint8) == 0x3D).all(), (
            "Unwritten baseline v_cache slot clobbered"
        )
        assert (flat_kcp[unwritten].view(torch.uint8) == 0x3C).all(), (
            "Unwritten prod k_cache slot clobbered"
        )
        assert (flat_vcp[unwritten].view(torch.uint8) == 0x3D).all(), (
            "Unwritten prod v_cache slot clobbered"
        )

        kc_exact = (
            (flat_kcf[slots].view(torch.uint8) == flat_kcb[slots].view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        vc_exact = (
            (flat_vcf[slots].view(torch.uint8) == flat_vcb[slots].view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        kv_rtol = 1.5e-1 if kv_dtype == "float8_e4m3fn" else 1e-2
        kv_atol = 2.5e-1 if kv_dtype == "float8_e4m3fn" else 2e-2
        prod_kv_rtol = 2.5e-1 if kv_dtype == "float8_e4m3fn" else 5e-2
        prod_kv_atol = 5.0e-1 if kv_dtype == "float8_e4m3fn" else 8e-2
        torch.testing.assert_close(kc_f_live, kc_b_live, rtol=kv_rtol, atol=kv_atol)
        torch.testing.assert_close(vc_f_live, vc_b_live, rtol=kv_rtol, atol=kv_atol)
        torch.testing.assert_close(
            kc_p_live, kc_b_live, rtol=prod_kv_rtol, atol=prod_kv_atol
        )
        torch.testing.assert_close(
            vc_p_live, vc_b_live, rtol=prod_kv_rtol, atol=prod_kv_atol
        )
        if kc_rope is not None and vc_rope is not None:
            flat_kcr = kc_rope.view(-1, shape.num_kv_heads, shape.head_dim_k)
            flat_vcr = vc_rope.view(-1, shape.num_kv_heads, shape.head_dim_v)
            assert (flat_kcr[unwritten].view(torch.uint8) == 0x3C).all(), (
                "Unwritten prod_rope k_cache slot clobbered"
            )
            assert (flat_vcr[unwritten].view(torch.uint8) == 0x3D).all(), (
                "Unwritten prod_rope v_cache slot clobbered"
            )
            torch.testing.assert_close(
                flat_kcr[slots].to(torch.float32),
                kc_b_live,
                rtol=prod_kv_rtol,
                atol=prod_kv_atol,
            )
            torch.testing.assert_close(
                flat_vcr[slots].to(torch.float32),
                vc_b_live,
                rtol=prod_kv_rtol,
                atol=prod_kv_atol,
            )
        assert kc_exact >= 0.99 and vc_exact >= 0.99, (
            f"KV cache byte parity drift: kc_exact={kc_exact:.6f} vc_exact={vc_exact:.6f}"
        )

        fused_us = _time_graph(g_fused, flush_buf, warmup=warmup, iters=iters)
        prod_us = _time_graph(g_prod, flush_buf, warmup=warmup, iters=iters)
        rope_us = (
            _time_graph(g_prod_rope, flush_buf, warmup=warmup, iters=iters)
            if g_prod_rope is not None
            else None
        )
        base_us = _time_graph(g_base, flush_buf, warmup=warmup, iters=iters)
        g_fused.reset()
        g_prod.reset()
        if g_prod_rope is not None:
            g_prod_rope.reset()
        g_base.reset()

    logical_b = _logical_bytes(
        shape, num_tokens, kv_dtype=kv_dtype, emit_q_fp8=emit_q_fp8
    )
    bw_gbs = (logical_b / (fused_us * 1e-6)) / 1e9 if fused_us > 0 else 0.0
    return {
        "shape": shape.name,
        "T": num_tokens,
        "fused_us": fused_us,
        "prod_us": prod_us,
        "vs_prod": prod_us / fused_us if fused_us > 0 else 0.0,
        "rope_us": rope_us,
        "vs_rope": (rope_us / fused_us)
        if (rope_us is not None and fused_us > 0)
        else None,
        "base_us": base_us,
        "vs_eager": base_us / fused_us if fused_us > 0 else 0.0,
        "bw_gbs": bw_gbs,
        "q_max_err": q_max_err,
        "q_exact": q_exact,
        "kc_exact": kc_exact,
        "vc_exact": vc_exact,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kv-dtype",
        choices=("float8_e4m3fn", "bfloat16"),
        default="float8_e4m3fn",
    )
    parser.add_argument("--emit-q-fp8", action="store_true")
    parser.add_argument(
        "--fp64-norm",
        action="store_true",
        help="Use FP64 RMSNorm in the fused kernel instead of FP32.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--flush-mib", type=int, default=128)
    parser.add_argument("--shape", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.iters < 1:
        raise SystemExit(f"--iters must be >= 1, got {args.iters}")
    if args.warmup < 0:
        raise SystemExit(f"--warmup must be >= 0, got {args.warmup}")
    if args.flush_mib < 0:
        raise SystemExit(f"--flush-mib must be >= 0, got {args.flush_mib}")

    shapes = tuple(
        s for s in DEFAULT_SHAPES if args.shape is None or s.name == args.shape
    )
    if not shapes:
        raise SystemExit(f"Unknown --shape {args.shape!r}")

    norm_precision = "fp64" if args.fp64_norm else "fp32"
    if args.dry_run:
        print(
            f"[DRY-RUN] FusedRopeFp8KvWriteKernel vs shipping FlashInfer/b12x "
            f"(prod + prod_rope + eager reference) | norm={norm_precision} oracle_norm=fp64 "
            f"kv_dtype={args.kv_dtype} emit_q_fp8={args.emit_q_fp8} "
            f"shapes={len(shapes)} tokens={len(DEFAULT_TOKENS)}"
        )
        for s in shapes:
            has_rope = _supports_prod_rope(
                s, kv_dtype=args.kv_dtype, emit_q_fp8=args.emit_q_fp8
            )
            for t in DEFAULT_TOKENS:
                lb = _logical_bytes(
                    s, t, kv_dtype=args.kv_dtype, emit_q_fp8=args.emit_q_fp8
                )
                print(
                    f"[OK] {s.name:8s} T={t:4d} Hq={s.num_q_heads:2d} Hkv={s.num_kv_heads:2d} "
                    f"Dk={s.head_dim_k:3d} Dv={s.head_dim_v:3d} R={s.rotary_dim:3d} "
                    f"{s.rope_style:11s} v_norm={int(s.has_v_norm)} "
                    f"prod_rope={int(has_rope)} logical_bytes={lb}"
                )
        return 0

    if not torch.cuda.is_available() or not is_supported():
        raise SystemExit("SM120/SM121 Blackwell GPU required (use --dry-run on CPU)")

    device = torch.device("cuda", torch.cuda.current_device())
    l2_bytes = int(
        getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0)
    )
    req_bytes = int(args.flush_mib) * 1024 * 1024
    eff_flush_bytes = max(req_bytes, 2 * l2_bytes) if req_bytes > 0 else 0
    flush_buf = (
        torch.randint(0, 255, (eff_flush_bytes,), dtype=torch.uint8, device=device)
        if eff_flush_bytes > 0
        else torch.empty((0,), dtype=torch.uint8, device=device)
    )

    print(
        f"FusedRopeFp8KvWriteKernel Benchmark vs shipping FlashInfer/b12x "
        f"(prod=fi.norm + fi.rope + {'b12x.static_fp8_quant + ' if args.emit_q_fp8 else ''}"
        f"b12x.paged_kv_write; rope=fi.norm + fi.rope_quantize_fp8_append_paged_kv_cache; "
        f"eager=reference) | norm={norm_precision} oracle_norm=fp64 "
        f"kv_dtype={args.kv_dtype} | timing=median after "
        f"{eff_flush_bytes / (1024 * 1024):.1f} MiB RMW L2 eviction sweep "
        f"(L2={l2_bytes / (1024 * 1024):.1f} MiB) | iters={args.iters}"
    )
    print(
        f"{'shape':8s} {'T':>4s} {'fused_us':>9s} {'prod_us':>9s} {'vs_prod':>8s} "
        f"{'rope_us':>9s} {'vs_rope':>8s} {'eager_us':>9s} {'eff_GB/s':>9s} "
        f"{'q_exact':>8s} {'k_exact':>8s} {'v_exact':>8s}"
    )
    for s in shapes:
        for t in DEFAULT_TOKENS:
            r = _run_case(
                s,
                t,
                kv_dtype=args.kv_dtype,
                emit_q_fp8=args.emit_q_fp8,
                fp64_norm=args.fp64_norm,
                warmup=args.warmup,
                iters=args.iters,
                flush_buf=flush_buf,
                device=device,
            )
            rope_s = (
                f"{r['rope_us']:9.2f}" if r["rope_us"] is not None else f"{'n/a':>9s}"
            )
            vs_rope_s = (
                f"{r['vs_rope']:7.2f}x" if r["vs_rope"] is not None else f"{'n/a':>8s}"
            )
            print(
                f"{r['shape']:8s} {r['T']:4d} {r['fused_us']:9.2f} {r['prod_us']:9.2f} "
                f"{r['vs_prod']:7.2f}x {rope_s} {vs_rope_s} {r['base_us']:9.2f} "
                f"{r['bw_gbs']:9.1f} {r['q_exact']:8.4f} {r['kc_exact']:8.4f} "
                f"{r['vc_exact']:8.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
