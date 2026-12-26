"""One-launch KDA speculative verification: short convolution + recovery verify + gated RMSNorm.

The unfused verify path launches three kernels per KDA layer: the speculative short
convolution (Triton), the CuTe recovery verification, and the Triton gated RMSNorm. This
module runs all three in one launch of 4- or 8-CTA clusters, one cluster per (request, value
head), one CTA per 32- or 16-row value tile, exactly the geometry of the verification kernel.

* Convolution: CTA ``t`` owns Q, K and V channels ``bt .. bt+b-1`` (b = block_v) of its head, so every
  channel's history is read and rewritten by one thread, as in the Triton kernel. V outputs
  stay in the CTA's shared memory; Q/K outputs are stored into every cluster CTA's shared
  memory (``st.shared::cluster``) before a cluster barrier. ``mixed_qkv`` is not written.
* Verification: the recovery recurrence of ``_recovery._Verify`` with its arithmetic
  unchanged; records (corrections, raw key/gate) are written as there.
* Output norm: every CTA stores its BF16 recurrence outputs into all cluster CTAs' shared
  memory; after a cluster barrier each CTA reduces the full 128 values of a (token, head)
  in the Triton kernel's order (warp butterfly 16..1 per 32 rows, then
  ``(w0 + w2) + (w1 + w3)``).
  ``div.full``/``rsqrt.approx.ftz``/``ex2.approx`` are those of the Triton PTX, so the
  gated output is bit-identical to the three-launch path.

No global scratch is used: every exchange goes through shared memory initialised in the
launch, so a shared, un-zeroed workspace cannot leak state between layers or calls.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint64, Uint8
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    ld_global_nc_l2_hint_v4_u32,
    ld_global_nc_v4_u32,
    set_block_rank,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.dsmem import (
    _is_offline_compile_worker,
    device_cluster_launch_supported,
)

from ._cute_kernels import _add, _fake_pointer, _numeric_type, _pointer

_LOG2E_NEG = -1.4426950408889634  # 0fBFB8AA3B, the constant of Triton's exp lowering


def _asm_f32(text, constraint, *args):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value() for a in args],
            text,
            constraint,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    return _asm_f32("ex2.approx.f32 $0, $1;", "=f,f", x)


@dsl_user_op
def _div_full(a, b, *, loc=None, ip=None):
    return _asm_f32("div.full.f32 $0, $1, $2;", "=f,f,f", a, b)


@dsl_user_op
def _rsqrt_ftz(x, *, loc=None, ip=None):
    return _asm_f32("rsqrt.approx.ftz.f32 $0, $1;", "=f,f", x)


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return _asm_f32("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", a, b, c)


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    return _asm_f32("mul.rn.f32 $0, $1, $2;", "=f,f,f", a, b)


@dsl_user_op
def _addrn(a, b, *, loc=None, ip=None):
    return _asm_f32("add.rn.f32 $0, $1, $2;", "=f,f,f", a, b)


@dsl_user_op
def _st_cluster(smem_ptr, rank, value, *, loc=None, ip=None):
    address = set_block_rank(smem_ptr, rank, loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [address, Float32(value).ir_value()],
        "st.shared::cluster.f32 [$0], $1;",
        "r,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _sigmoid_triton(x):
    """``1 / (1 + exp(-x))`` as Triton lowers it (mul by -log2 e, ex2.approx, div.full)."""
    return _div_full(
        Float32(1.0), _addrn(_ex2(_mul(x, Float32(_LOG2E_NEG))), Float32(1.0))
    )


@dsl_user_op
def _ld_global_nc_l2_hint_f32(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Float32:
    """32-bit read-only global load with L2::evict_first cache hint."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(cache_policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L2::cache_hint.f32 $0, [$1], $2;",
            "=f,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _FusedVerify:
    def __init__(self, query, conv, block_v, conv_strides, weight_type, norm_type):
        self.heads = query.value_heads
        self.window = query.state_index_columns
        self.block_v = block_v
        self.tiles = 128 // block_v
        self.null = query.null_state_index if query.null_state_index is not None else -1
        self.strides = query.kda_strides
        self.width = self.heads * 128
        self.spec = conv.max_speculative_tokens
        self.history = conv.state_length
        self.capacity_positions = conv.state_capacity
        self.kernel_size = conv.kernel_size
        self.x_stride = conv.input_row_stride
        self.channel_stride, self.position_stride = conv_strides
        self.weight_type = weight_type
        self.norm_type = norm_type
        self.nq = self.spec + 1

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        gate: cute.Pointer,
        beta: cute.Pointer,
        a_log: cute.Pointer,
        bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        corrections: cute.Pointer,
        kg: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        correction_stride: Int64,
        kg_stride: Int64,
        beta_row_stride: Int64,
        beta_head_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        capacity: Int32,
        token_capacity: Int32,
        scale: Float32,
        lower: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            gate,
            beta,
            a_log,
            bias,
            state,
            starts,
            indices,
            live_seqs,
            live_tokens,
            output,
            z,
            norm_weight,
            corrections,
            kg,
            conv_slot_stride,
            index_stride,
            state_stride,
            correction_stride,
            kg_stride,
            beta_row_stride,
            beta_head_stride,
            z_row_stride,
            z_head_stride,
            capacity,
            token_capacity,
            scale,
            lower,
            eps,
        ).launch(
            grid=(self.tiles, capacity * self.heads, 1),
            block=(self.block_v * 8, 1, 1),
            cluster=(self.tiles, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        gate: cute.Pointer,
        beta: cute.Pointer,
        a_log: cute.Pointer,
        bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        corrections: cute.Pointer,
        kg: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        correction_stride: Int64,
        kg_stride: Int64,
        beta_row_stride: Int64,
        beta_head_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        capacity: Int32,
        token_capacity: Int32,
        scale: Float32,
        lower: Float32,
        eps: Float32,
    ):
        tile, request_head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile = Int32(tile)
        request = Int32(request_head) // self.heads
        head = Int32(request_head) % self.heads
        tid = Int32(tid)
        lane = tid % 32
        warp = tid // 32
        warps = self.block_v * 8 // 32
        threads = self.block_v * 8
        key_lane = tid % 8
        local_row = tid // 8
        row = tile * self.block_v + local_row

        smem = cutlass.utils.SmemAllocator()
        # V convolution outputs of this CTA's rows: [row][relative token]; Q/K go to every CTA's ``vectors``.
        conv_out = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.block_v * self.nq,)),
            byte_alignment=16,
        )
        vectors = smem.allocate_tensor(
            Float32,
            cute.make_layout((3, self.window, 128), stride=(self.window * 128, 128, 1)),
            byte_alignment=16,
        )
        # Every CTA receives the whole head's BF16 recurrence outputs, [token][row].
        decoded_all = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.window, 128), stride=(128, 1)),
            byte_alignment=16,
        )
        inverse_rms = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        inv_beta = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )

        # Rows past the live tokens: the norm kernel's zero fill, done once by request 0's clusters.
        bounded_tokens = cutlass.max(
            Int32(0), cutlass.min(Int32(live_tokens[0]), token_capacity)
        )
        if request == 0:
            token = bounded_tokens + tid // self.block_v
            while token < token_capacity:
                off = (
                    Int64(token) * self.strides[9]
                    + head.to(Int64) * self.strides[10]
                    + (tile * self.block_v + tid % self.block_v).to(Int64)
                )
                output[off] = BFloat16(0.0)
                token += threads // self.block_v

        seqs = Int32(live_seqs[0])
        # Cluster-uniform: every CTA of the cluster shares request and head.
        if request < seqs and request < capacity:
            start = Int32(starts[request])
            end = Int32(starts[request + 1])
            count = end - start
            # Peers' shared memory may be written only once every CTA of the cluster runs.
            # Overlap independent hoisted inv_beta + gate decay exp with cluster_wait.
            cute.arch.cluster_arrive_relaxed()
            source = Int64(indices[request.to(Int64) * index_stride])
            a = cute.math.exp(Float32(a_log[head]), fastmath=False)
            if source != self.null:
                if tid < self.window and tid < count:
                    token = Int64(start + tid)
                    bv = Float32(
                        beta[
                            token * beta_row_stride + head.to(Int64) * beta_head_stride
                        ]
                    )
                    inv_beta[tid] = Float32(1.0) + cute.math.exp(-bv, fastmath=False)
                for step in cutlass.range_constexpr(
                    (self.window * 128 + threads - 1) // threads
                ):
                    index = tid + step * threads
                    pos = index // 128
                    column = index % 128
                    if index < self.window * 128 and pos < count:
                        token = Int64(start + pos)
                        raw = Float32(
                            gate[
                                token * self.strides[1]
                                + head.to(Int64) * self.strides[2]
                                + column.to(Int64)
                            ]
                        )
                        biased = raw + Float32(
                            bias[head.to(Int64) * self.strides[5] + column.to(Int64)]
                        )
                        activated = lower / (
                            1.0 + cute.math.exp(-a * biased, fastmath=False)
                        )
                        vectors[2, pos, column] = cute.math.exp(
                            activated, fastmath=False
                        )
                        if tile == 0:
                            kg_base = (
                                source * kg_stride
                                + (head.to(Int64) * self.window + Int64(pos)) * 256
                            )
                            kg[kg_base + 128 + column.to(Int64)] = BFloat16(raw)
            cute.arch.cluster_wait()

            # ---- 1. speculative short convolution of this CTA's 3 x block_v channels ----
            if tid < 3 * self.block_v:
                part = tid // self.block_v
                column = tile * self.block_v + tid % self.block_v
                channel = part * self.width + head * 128 + column
                slot = Int64(conv_slots[request])
                fresh_value = Int32(fresh[request])
                rollback = cutlass.min(Int32(accepted[request]) - 1, Int32(self.spec))
                state_base = (
                    slot * conv_slot_stride + Int64(channel) * self.channel_stride
                )
                history = cute.make_rmem_tensor((self.history,), Float32)
                for position in cutlass.range_constexpr(self.history):
                    history[position] = Float32(0.0)
                    source_position = Int32(position) + rollback
                    if (
                        slot >= 0
                        and fresh_value == 0
                        and source_position >= 0
                        and source_position < self.capacity_positions
                    ):
                        history[position] = Float32(
                            conv_state[
                                state_base
                                + Int64(source_position) * self.position_stride
                            ]
                        )
                query = cute.make_rmem_tensor((self.nq,), Float32)
                for relative in cutlass.range_constexpr(self.nq):
                    query[relative] = Float32(0.0)
                    if relative < count:
                        query[relative] = Float32(
                            x[Int64(start + relative) * self.x_stride + Int64(channel)]
                        )
                weights = cute.make_rmem_tensor((self.kernel_size,), Float32)
                for tap in cutlass.range_constexpr(self.kernel_size):
                    weights[tap] = Float32(
                        conv_weight[Int64(channel) * self.kernel_size + tap]
                    )
                for relative in cutlass.range_constexpr(self.nq):
                    if relative < count:
                        accumulator = Float32(0.0)
                        for tap in cutlass.range_constexpr(self.kernel_size):
                            lag = self.kernel_size - 1 - tap
                            if cutlass.const_expr(relative >= lag):
                                accumulator = _fma(
                                    query[relative - lag], weights[tap], accumulator
                                )
                            elif cutlass.const_expr(self.history + relative >= lag):
                                accumulator = _fma(
                                    history[self.history + relative - lag],
                                    weights[tap],
                                    accumulator,
                                )
                        convolved = Float32(BFloat16(accumulator))
                        activated = Float32(
                            BFloat16(_mul(_sigmoid_triton(convolved), convolved))
                        )
                        if slot < 0:
                            activated = Float32(0.0)
                        if part == 2:
                            conv_out[(tid % self.block_v) * self.nq + relative] = (
                                activated
                            )
                        else:
                            if cutlass.const_expr(relative < self.window):
                                # Q/K columns are needed by every CTA of the cluster: push them.
                                target = vectors.iterator + (
                                    (part * self.window + relative) * 128 + column
                                )
                                for peer in cutlass.range_constexpr(self.tiles):
                                    _st_cluster(target, Int32(peer), activated)
                if slot >= 0 and count > 0:
                    for position in cutlass.range_constexpr(self.history):
                        value = Float32(0.0)
                        if cutlass.const_expr(position + 1 < self.history):
                            value = history[position + 1]
                        else:
                            value = query[position + 1 - self.history]
                        conv_state[
                            state_base + Int64(position) * self.position_stride
                        ] = BFloat16(value)
                    for candidate in cutlass.range_constexpr(self.spec):
                        conv_state[
                            state_base
                            + Int64(self.history + candidate) * self.position_stride
                        ] = BFloat16(query[candidate + 1])
            # Overlap state DRAM load with cluster_arrive -> cluster_wait.
            cute.arch.cluster_arrive()
            s = cute.make_rmem_tensor((16,), Float32)
            if source != self.null:
                state_l2_policy = create_l2_evict_first_policy()
                state_row_addr = Int64(state.toint()) + (
                    source * state_stride
                    + head.to(Int64) * self.strides[7]
                    + row.to(Int64) * self.strides[8]
                ) * Int64(4)
                for j in cutlass.range_constexpr(16):
                    s[j] = _ld_global_nc_l2_hint_f32(
                        state_row_addr + Int64((key_lane + j * 8) * 4),
                        state_l2_policy,
                    )
            cute.arch.cluster_wait()

            # ---- 2. recovery verification (arithmetic of _recovery._Verify) ----
            if source == self.null:
                for pos in cutlass.range_constexpr(self.window):
                    if pos < count and key_lane == 0:
                        for peer in cutlass.range_constexpr(self.tiles):
                            _st_cluster(
                                decoded_all.iterator + (pos * 128 + row),
                                Int32(peer),
                                Float32(0.0),
                            )
            else:
                values = cute.make_rmem_tensor((self.window,), Float32)
                for pos in cutlass.range_constexpr(self.window):
                    values[pos] = Float32(0.0)
                    if pos < count:
                        values[pos] = Float32(conv_out[local_row * self.nq + pos])
                for step in cutlass.range_constexpr((self.window + warps - 1) // warps):
                    pos = warp + step * warps
                    if pos < count:
                        kg_base = (
                            source * kg_stride
                            + (head.to(Int64) * self.window + Int64(pos)) * 256
                        )
                        qsum = Float32(0.0)
                        ksum = Float32(0.0)
                        for j in cutlass.range_constexpr(4):
                            k = lane + j * 32
                            qv = Float32(vectors[0, pos, k])
                            kv = Float32(vectors[1, pos, k])
                            qsum += qv * qv
                            ksum += kv * kv
                            if tile == 0:
                                kg[kg_base + k.to(Int64)] = BFloat16(kv)
                        qinv = cute.math.rsqrt(
                            warp_reduce(qsum, _add) + 1.0e-6, fastmath=False
                        )
                        kinv = cute.math.rsqrt(
                            warp_reduce(ksum, _add) + 1.0e-6, fastmath=False
                        )
                        for j in cutlass.range_constexpr(4):
                            k = lane + j * 32
                            vectors[0, pos, k] = (
                                Float32(vectors[0, pos, k]) * qinv * scale
                            )
                            vectors[1, pos, k] = Float32(vectors[1, pos, k]) * kinv
                cute.arch.sync_threads()
                for pos in cutlass.range_constexpr(self.window):
                    if pos < count:
                        denom = Float32(inv_beta[pos])
                        dot = Float32(0.0)
                        for j in cutlass.range_constexpr(16):
                            k = key_lane + j * 8
                            s[j] = s[j] * Float32(vectors[2, pos, k])
                            dot += s[j] * Float32(vectors[1, pos, k])
                        dot = warp_reduce(dot, _add, 8)
                        delta = (values[pos] - dot) / denom
                        decoded = Float32(0.0)
                        for j in cutlass.range_constexpr(16):
                            k = key_lane + j * 8
                            s[j] = s[j] + delta * Float32(vectors[1, pos, k])
                            decoded += s[j] * Float32(vectors[0, pos, k])
                        decoded = warp_reduce(decoded, _add, 8)
                        if key_lane == 0:
                            rounded = Float32(BFloat16(decoded))
                            for peer in cutlass.range_constexpr(self.tiles):
                                _st_cluster(
                                    decoded_all.iterator + (pos * 128 + row),
                                    Int32(peer),
                                    rounded,
                                )
                            record = (
                                source * correction_stride
                                + (head.to(Int64) * self.window + Int64(pos)) * 128
                                + row.to(Int64)
                            )
                            corrections[record] = delta
            # Overlap z & norm_weight DRAM loads with cluster_arrive -> cluster_wait.
            cute.arch.cluster_arrive()
            norm_pos = key_lane
            gate_input = Float32(0.0)
            norm_value = Float32(norm_weight[row])
            if norm_pos < count:
                gate_input = Float32(
                    z[
                        Int64(start + norm_pos) * z_row_stride
                        + head.to(Int64) * z_head_stride
                        + row.to(Int64)
                    ]
                )
            cute.arch.cluster_wait()

            # ---- 3. gated RMSNorm in the Triton kernel's reduction order: 4 warps x 32 lanes, butterfly
            # 16, 8, 4, 2, 1 inside a warp, then (w0 + w2) + (w1 + w3); one warp per token here.
            for step in cutlass.range_constexpr((self.window + warps - 1) // warps):
                pos = warp + step * warps
                if pos < count:
                    sums = cute.make_rmem_tensor((4,), Float32)
                    for w in cutlass.range_constexpr(4):
                        value = Float32(decoded_all[pos, w * 32 + lane])
                        square = _mul(value, value)
                        for level in cutlass.range_constexpr(5):
                            square = _addrn(
                                square,
                                cute.arch.shuffle_sync_bfly(square, offset=16 >> level),
                            )
                        sums[w] = square
                    total = _addrn(_addrn(sums[0], sums[2]), _addrn(sums[1], sums[3]))
                    if lane == 0:
                        inverse_rms[pos] = _rsqrt_ftz(
                            _addrn(eps, _div_full(total, Float32(128.0)))
                        )
            cute.arch.sync_threads()
            if norm_pos < count:
                token = Int64(start + norm_pos)
                normalized = _mul(
                    Float32(inverse_rms[norm_pos]), Float32(decoded_all[norm_pos, row])
                )
                weighted = _mul(normalized, norm_value)
                off = (
                    token * self.strides[9]
                    + head.to(Int64) * self.strides[10]
                    + row.to(Int64)
                )
                output[off] = BFloat16(_mul(weighted, _sigmoid_triton(gate_input)))


class _ScalarGdnFusedVerify:
    """One-launch scalar-GDN speculative verification: short conv + recovery + gated RMSNorm.

    Each cluster owns one ``(request, key_head)`` and processes all ``value_heads // key_heads``
    value heads sharing that key head sequentially, so Q/K convolution, Q/K history updates,
    Q/K L2 normalization, and normalized-key recording execute once per key head with no
    inter-cluster races and zero global scratch.
    """

    def __init__(
        self,
        query,
        conv,
        block_v,
        conv_strides,
        weight_type,
        norm_type,
        *,
        round_normalized: bool = False,
        record_width: int | None = None,
    ):
        self.key_heads = query.key_heads
        self.value_heads = query.value_heads
        self.group_size = self.value_heads // self.key_heads
        self.window = query.state_index_columns
        self.record_width = self.window if record_width is None else int(record_width)
        self.block_v = block_v
        self.tiles = 128 // block_v
        self.null = query.null_state_index if query.null_state_index is not None else -1
        self.spec = conv.max_speculative_tokens
        self.history = conv.state_length
        self.capacity_positions = conv.state_capacity
        self.kernel_size = conv.kernel_size
        self.x_stride = conv.input_row_stride
        self.channel_stride, self.position_stride = conv_strides
        self.weight_type = weight_type
        self.norm_type = norm_type
        self.nq = self.spec + 1
        self.silu_gate = query.gate_activation == "silu"
        self.round_normalized = bool(round_normalized)
        self.bf16_norm_weight = norm_type is BFloat16
        self.out_row_stride = self.value_heads * 128

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        a_in: cute.Pointer,
        b_in: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        delta_out: cute.Pointer,
        keys_out: cute.Pointer,
        decay_out: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        delta_stride: Int64,
        keys_stride: Int64,
        decay_stride: Int64,
        a_row_stride: Int64,
        a_head_stride: Int64,
        b_row_stride: Int64,
        b_head_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        capacity: Int32,
        token_capacity: Int32,
        scale: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            a_in,
            b_in,
            a_log,
            dt_bias,
            state,
            starts,
            indices,
            live_seqs,
            live_tokens,
            output,
            z,
            norm_weight,
            delta_out,
            keys_out,
            decay_out,
            conv_slot_stride,
            index_stride,
            state_stride,
            delta_stride,
            keys_stride,
            decay_stride,
            a_row_stride,
            a_head_stride,
            b_row_stride,
            b_head_stride,
            z_row_stride,
            z_head_stride,
            capacity,
            token_capacity,
            scale,
            eps,
        ).launch(
            grid=(self.tiles, capacity * self.key_heads, 1),
            block=(self.block_v * 8, 1, 1),
            cluster=(self.tiles, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        a_in: cute.Pointer,
        b_in: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        delta_out: cute.Pointer,
        keys_out: cute.Pointer,
        decay_out: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        delta_stride: Int64,
        keys_stride: Int64,
        decay_stride: Int64,
        a_row_stride: Int64,
        a_head_stride: Int64,
        b_row_stride: Int64,
        b_head_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        capacity: Int32,
        token_capacity: Int32,
        scale: Float32,
        eps: Float32,
    ):
        tile, request_key_head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tile = Int32(tile)
        request = Int32(request_key_head) // self.key_heads
        key_head = Int32(request_key_head) % self.key_heads
        tid = Int32(tid)
        lane = tid % 32
        warp = tid // 32
        warps = self.block_v * 8 // 32
        threads = self.block_v * 8
        key_lane = tid % 8
        local_row = tid // 8
        row = tile * self.block_v + local_row

        smem = cutlass.utils.SmemAllocator()
        conv_out = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.block_v * self.nq,)),
            byte_alignment=16,
        )
        # Normalized Q and K shared across all value heads of this key_head.
        vectors = smem.allocate_tensor(
            Float32,
            cute.make_layout((2, self.window, 128), stride=(self.window * 128, 128, 1)),
            byte_alignment=16,
        )
        decoded_all = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.window, 128), stride=(128, 1)),
            byte_alignment=16,
        )
        inverse_rms = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        scalar_decay = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        beta_val = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )

        # Rows past the live tokens: zero fill done once by request 0's clusters.
        bounded_tokens = cutlass.max(
            Int32(0), cutlass.min(Int32(live_tokens[0]), token_capacity)
        )
        if request == 0:
            for g in cutlass.range_constexpr(self.group_size):
                zero_head = key_head * self.group_size + Int32(g)
                token = bounded_tokens + tid // self.block_v
                while token < token_capacity:
                    off = (
                        Int64(token) * Int64(self.out_row_stride)
                        + zero_head.to(Int64) * Int64(128)
                        + (tile * self.block_v + tid % self.block_v).to(Int64)
                    )
                    output[off] = BFloat16(0.0)
                    token += threads // self.block_v

        seqs = Int32(live_seqs[0])
        if request < seqs and request < capacity:
            start = Int32(starts[request])
            end = Int32(starts[request + 1])
            count = end - start
            cute.arch.cluster_arrive_relaxed()
            source = Int64(indices[request.to(Int64) * index_stride])
            norm_value = Float32(norm_weight[row])
            slot = Int64(conv_slots[request])
            fresh_value = Int32(fresh[request])
            rollback = cutlass.min(Int32(accepted[request]) - 1, Int32(self.spec))
            cute.arch.cluster_wait()

            # ---- 1a. Q and K short convolution (once per key_head) ----
            if tid < 2 * self.block_v:
                part = tid // self.block_v
                column = tile * self.block_v + tid % self.block_v
                channel = (part * self.key_heads + key_head) * 128 + column
                state_base = (
                    slot * conv_slot_stride + Int64(channel) * self.channel_stride
                )
                history = cute.make_rmem_tensor((self.history,), Float32)
                for position in cutlass.range_constexpr(self.history):
                    history[position] = Float32(0.0)
                    source_position = Int32(position) + rollback
                    if (
                        slot >= 0
                        and fresh_value == 0
                        and source_position >= 0
                        and source_position < self.capacity_positions
                    ):
                        history[position] = Float32(
                            conv_state[
                                state_base
                                + Int64(source_position) * self.position_stride
                            ]
                        )
                query = cute.make_rmem_tensor((self.nq,), Float32)
                for relative in cutlass.range_constexpr(self.nq):
                    query[relative] = Float32(0.0)
                    if relative < count:
                        query[relative] = Float32(
                            x[Int64(start + relative) * self.x_stride + Int64(channel)]
                        )
                weights = cute.make_rmem_tensor((self.kernel_size,), Float32)
                for tap in cutlass.range_constexpr(self.kernel_size):
                    weights[tap] = Float32(
                        conv_weight[Int64(channel) * self.kernel_size + tap]
                    )
                for relative in cutlass.range_constexpr(self.nq):
                    if relative < count:
                        accumulator = Float32(0.0)
                        for tap in cutlass.range_constexpr(self.kernel_size):
                            lag = self.kernel_size - 1 - tap
                            if cutlass.const_expr(relative >= lag):
                                accumulator = _fma(
                                    query[relative - lag], weights[tap], accumulator
                                )
                            elif cutlass.const_expr(self.history + relative >= lag):
                                accumulator = _fma(
                                    history[self.history + relative - lag],
                                    weights[tap],
                                    accumulator,
                                )
                        convolved = Float32(BFloat16(accumulator))
                        activated = Float32(
                            BFloat16(_mul(_sigmoid_triton(convolved), convolved))
                        )
                        if slot < 0:
                            activated = Float32(0.0)
                        if cutlass.const_expr(relative < self.window):
                            target = vectors.iterator + (
                                (part * self.window + relative) * 128 + column
                            )
                            for peer in cutlass.range_constexpr(self.tiles):
                                _st_cluster(target, Int32(peer), activated)
                if slot >= 0 and count > 0:
                    for position in cutlass.range_constexpr(self.history):
                        value = Float32(0.0)
                        if cutlass.const_expr(position + 1 < self.history):
                            value = history[position + 1]
                        else:
                            value = query[position + 1 - self.history]
                        conv_state[
                            state_base + Int64(position) * self.position_stride
                        ] = BFloat16(value)
                    for candidate in cutlass.range_constexpr(self.spec):
                        conv_state[
                            state_base
                            + Int64(self.history + candidate) * self.position_stride
                        ] = BFloat16(query[candidate + 1])

            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            # ---- 1b. Q and K L2 normalization + normalized key recording (once per key_head) ----
            if source != self.null:
                for step in cutlass.range_constexpr((self.window + warps - 1) // warps):
                    pos = warp + step * warps
                    if pos < count:
                        qsum = Float32(0.0)
                        ksum = Float32(0.0)
                        for j in cutlass.range_constexpr(4):
                            k = lane + j * 32
                            qv = Float32(vectors[0, pos, k])
                            kv = Float32(vectors[1, pos, k])
                            qsum += qv * qv
                            ksum += kv * kv
                        qinv = cute.math.rsqrt(
                            warp_reduce(qsum, _add) + 1.0e-6, fastmath=False
                        )
                        kinv = cute.math.rsqrt(
                            warp_reduce(ksum, _add) + 1.0e-6, fastmath=False
                        )
                        keys_base = (
                            request.to(Int64) * keys_stride
                            + (key_head.to(Int64) * self.record_width + Int64(pos))
                            * 128
                        )
                        for j in cutlass.range_constexpr(4):
                            k = lane + j * 32
                            q_norm = Float32(vectors[0, pos, k]) * qinv * scale
                            k_norm = Float32(vectors[1, pos, k]) * kinv
                            vectors[0, pos, k] = q_norm
                            vectors[1, pos, k] = k_norm
                            if tile == 0:
                                keys_out[keys_base + k.to(Int64)] = k_norm
            cute.arch.sync_threads()

            # ---- 2. Per-value-head V conv, scalar-GDN recurrence, and gated RMSNorm ----
            for g in cutlass.range_constexpr(self.group_size):
                head = key_head * self.group_size + Int32(g)
                # 2a. V short convolution for this CTA's block_v channels of this value head.
                if tid < self.block_v:
                    column = tile * self.block_v + tid
                    channel = (2 * self.key_heads + head) * 128 + column
                    state_base = (
                        slot * conv_slot_stride + Int64(channel) * self.channel_stride
                    )
                    history = cute.make_rmem_tensor((self.history,), Float32)
                    for position in cutlass.range_constexpr(self.history):
                        history[position] = Float32(0.0)
                        source_position = Int32(position) + rollback
                        if (
                            slot >= 0
                            and fresh_value == 0
                            and source_position >= 0
                            and source_position < self.capacity_positions
                        ):
                            history[position] = Float32(
                                conv_state[
                                    state_base
                                    + Int64(source_position) * self.position_stride
                                ]
                            )
                    query = cute.make_rmem_tensor((self.nq,), Float32)
                    for relative in cutlass.range_constexpr(self.nq):
                        query[relative] = Float32(0.0)
                        if relative < count:
                            query[relative] = Float32(
                                x[
                                    Int64(start + relative) * self.x_stride
                                    + Int64(channel)
                                ]
                            )
                    weights = cute.make_rmem_tensor((self.kernel_size,), Float32)
                    for tap in cutlass.range_constexpr(self.kernel_size):
                        weights[tap] = Float32(
                            conv_weight[Int64(channel) * self.kernel_size + tap]
                        )
                    for relative in cutlass.range_constexpr(self.nq):
                        if relative < count:
                            accumulator = Float32(0.0)
                            for tap in cutlass.range_constexpr(self.kernel_size):
                                lag = self.kernel_size - 1 - tap
                                if cutlass.const_expr(relative >= lag):
                                    accumulator = _fma(
                                        query[relative - lag], weights[tap], accumulator
                                    )
                                elif cutlass.const_expr(self.history + relative >= lag):
                                    accumulator = _fma(
                                        history[self.history + relative - lag],
                                        weights[tap],
                                        accumulator,
                                    )
                            convolved = Float32(BFloat16(accumulator))
                            activated = Float32(
                                BFloat16(_mul(_sigmoid_triton(convolved), convolved))
                            )
                            if slot < 0:
                                activated = Float32(0.0)
                            conv_out[tid * self.nq + relative] = activated
                    if slot >= 0 and count > 0:
                        for position in cutlass.range_constexpr(self.history):
                            value = Float32(0.0)
                            if cutlass.const_expr(position + 1 < self.history):
                                value = history[position + 1]
                            else:
                                value = query[position + 1 - self.history]
                            conv_state[
                                state_base + Int64(position) * self.position_stride
                            ] = BFloat16(value)
                        for candidate in cutlass.range_constexpr(self.spec):
                            conv_state[
                                state_base
                                + Int64(self.history + candidate) * self.position_stride
                            ] = BFloat16(query[candidate + 1])

                # 2b. Scalar decay & BF16-rounded beta for this value head + DRAM state load.
                s = cute.make_rmem_tensor((16,), Float32)
                if source != self.null:
                    if tid < self.window and tid < count:
                        token = Int64(start + tid)
                        a_scale = cute.math.exp(Float32(a_log[head]), fastmath=False)
                        a_val = Float32(
                            a_in[token * a_row_stride + head.to(Int64) * a_head_stride]
                        ) + Float32(dt_bias[head])
                        softplus = a_val
                        if a_val <= Float32(20.0):
                            softplus = cute.math.log1p(
                                cute.math.exp(a_val, fastmath=False), fastmath=False
                            )
                        dec = cute.math.exp(-a_scale * softplus, fastmath=False)
                        scalar_decay[tid] = dec
                        bv = Float32(
                            b_in[token * b_row_stride + head.to(Int64) * b_head_stride]
                        )
                        beta_val[tid] = Float32(BFloat16(_sigmoid_triton(bv)))
                        if tile == 0:
                            decay_off = (
                                request.to(Int64) * decay_stride
                                + head.to(Int64) * self.record_width
                                + Int64(tid)
                            )
                            decay_out[decay_off] = dec
                    state_l2_policy = create_l2_evict_first_policy()
                    state_row_addr = Int64(state.toint()) + (
                        source * state_stride
                        + head.to(Int64) * Int64(128 * 128)
                        + row.to(Int64) * Int64(128)
                    ) * Int64(4)
                    for j in cutlass.range_constexpr(4):
                        word_vec = ld_global_nc_l2_hint_v4_u32(
                            state_row_addr
                            + Int64((j * 32 + key_lane * Int32(4)) * Int32(4)),
                            state_l2_policy,
                        )
                        for elem in cutlass.range_constexpr(4):
                            s[j * 4 + elem] = u32_as_f32(word_vec[elem])

                # For g > 0, wait for peers to finish reading decoded_all from g - 1.
                if cutlass.const_expr(g > 0):
                    cute.arch.cluster_wait()
                cute.arch.sync_threads()

                # 2c. Scalar-GDN recurrence for this value head.
                if source == self.null:
                    for pos in cutlass.range_constexpr(self.window):
                        if pos < count and key_lane == 0:
                            for peer in cutlass.range_constexpr(self.tiles):
                                _st_cluster(
                                    decoded_all.iterator + (pos * 128 + row),
                                    Int32(peer),
                                    Float32(0.0),
                                )
                else:
                    values = cute.make_rmem_tensor((self.window,), Float32)
                    for pos in cutlass.range_constexpr(self.window):
                        values[pos] = Float32(0.0)
                        if pos < count:
                            values[pos] = Float32(conv_out[local_row * self.nq + pos])
                    for pos in cutlass.range_constexpr(self.window):
                        if pos < count:
                            dec = Float32(scalar_decay[pos])
                            b_pos = Float32(beta_val[pos])
                            dot = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                k0 = Int32(j * 32) + key_lane * Int32(4)
                                for elem in cutlass.range_constexpr(4):
                                    s_val = s[j * 4 + elem] * dec
                                    s[j * 4 + elem] = s_val
                                    dot += s_val * Float32(
                                        vectors[1, pos, k0 + Int32(elem)]
                                    )
                            dot = warp_reduce(dot, _add, 8)
                            delta = (values[pos] - dot) * b_pos
                            decoded = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                k0 = Int32(j * 32) + key_lane * Int32(4)
                                for elem in cutlass.range_constexpr(4):
                                    s_val = s[j * 4 + elem] + delta * Float32(
                                        vectors[1, pos, k0 + Int32(elem)]
                                    )
                                    s[j * 4 + elem] = s_val
                                    decoded += s_val * Float32(
                                        vectors[0, pos, k0 + Int32(elem)]
                                    )
                            decoded = warp_reduce(decoded, _add, 8)
                            if key_lane == 0:
                                rounded = Float32(BFloat16(decoded))
                                for peer in cutlass.range_constexpr(self.tiles):
                                    _st_cluster(
                                        decoded_all.iterator + (pos * 128 + row),
                                        Int32(peer),
                                        rounded,
                                    )
                                record = (
                                    request.to(Int64) * delta_stride
                                    + (head.to(Int64) * self.record_width + Int64(pos))
                                    * 128
                                    + row.to(Int64)
                                )
                                delta_out[record] = delta

                # Overlap z DRAM load with cluster_arrive -> cluster_wait.
                cute.arch.cluster_arrive()
                norm_pos = key_lane
                gate_input = Float32(0.0)
                if norm_pos < count:
                    gate_input = Float32(
                        z[
                            Int64(start + norm_pos) * z_row_stride
                            + head.to(Int64) * z_head_stride
                            + row.to(Int64)
                        ]
                    )
                cute.arch.cluster_wait()

                # 2d. Gated RMSNorm for this value head.
                for step in cutlass.range_constexpr((self.window + warps - 1) // warps):
                    pos = warp + step * warps
                    if pos < count:
                        sums = cute.make_rmem_tensor((4,), Float32)
                        for w in cutlass.range_constexpr(4):
                            value = Float32(decoded_all[pos, w * 32 + lane])
                            square = _mul(value, value)
                            for level in cutlass.range_constexpr(5):
                                square = _addrn(
                                    square,
                                    cute.arch.shuffle_sync_bfly(
                                        square, offset=16 >> level
                                    ),
                                )
                            sums[w] = square
                        total = _addrn(
                            _addrn(sums[0], sums[2]), _addrn(sums[1], sums[3])
                        )
                        if lane == 0:
                            inverse_rms[pos] = _rsqrt_ftz(
                                _addrn(eps, _div_full(total, Float32(128.0)))
                            )
                cute.arch.sync_threads()
                if norm_pos < count:
                    token = Int64(start + norm_pos)
                    normalized = _mul(
                        Float32(inverse_rms[norm_pos]),
                        Float32(decoded_all[norm_pos, row]),
                    )
                    if cutlass.const_expr(self.round_normalized):
                        normalized = Float32(BFloat16(normalized))
                        if cutlass.const_expr(self.bf16_norm_weight):
                            weighted = Float32(BFloat16(_mul(normalized, norm_value)))
                        else:
                            weighted = _mul(normalized, norm_value)
                    else:
                        weighted = _mul(normalized, norm_value)
                    gate_act = _sigmoid_triton(gate_input)
                    if cutlass.const_expr(self.silu_gate):
                        gate_act = _mul(gate_input, gate_act)
                    off = (
                        token * Int64(self.out_row_stride)
                        + head.to(Int64) * Int64(128)
                        + row.to(Int64)
                    )
                    output[off] = BFloat16(_mul(weighted, gate_act))

                if cutlass.const_expr(g + 1 < self.group_size):
                    cute.arch.sync_threads()
                    cute.arch.cluster_arrive()


class _ScalarGdnQkConvNormPdl:
    """Q/K short convolution, history update, and L2 normalization for grouped scalar-GDN.

    Launches one 128-thread CTA per (request, key_head) and triggers dependent
    launch immediately so the paired value-head recurrence kernel overlaps V
    convolution and FP32 state loads across all value heads.
    """

    def __init__(
        self,
        query,
        conv,
        conv_strides,
        weight_type,
        *,
        record_width: int,
        use_pdl: bool,
    ):
        self.key_heads = int(query.key_heads)
        self.value_heads = int(query.value_heads)
        self.window = int(query.state_index_columns)
        self.record_width = int(record_width)
        self.null = query.null_state_index if query.null_state_index is not None else -1
        self.spec = int(conv.max_speculative_tokens)
        self.nq = self.spec + 1
        self.history = int(conv.state_length)
        self.capacity_positions = int(conv.state_capacity)
        self.kernel_size = int(conv.kernel_size)
        self.x_stride = int(conv.input_row_stride)
        self.channel_stride, self.position_stride = conv_strides
        self.weight_type = weight_type
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        q_norm_out: cute.Pointer,
        keys_out: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        q_norm_stride: Int64,
        keys_stride: Int64,
        capacity: Int32,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            starts,
            indices,
            live_seqs,
            q_norm_out,
            keys_out,
            conv_slot_stride,
            index_stride,
            q_norm_stride,
            keys_stride,
            capacity,
            scale,
        ).launch(
            grid=(capacity * Int32(self.key_heads), 1, 1),
            block=(128, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        q_norm_out: cute.Pointer,
        keys_out: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        q_norm_stride: Int64,
        keys_stride: Int64,
        capacity: Int32,
        scale: Float32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        rk_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        rk = Int32(rk_x)
        tid = Int32(tid_x)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        request = rk // Int32(self.key_heads)
        key_head = rk % Int32(self.key_heads)

        smem = cutlass.utils.SmemAllocator()
        vectors = smem.allocate_tensor(
            Float32,
            cute.make_layout((2, self.window, 128), stride=(self.window * 128, 128, 1)),
            byte_alignment=16,
        )

        seqs = Int32(live_seqs[0])
        if request < seqs and request < capacity:
            start = Int32(starts[request])
            end = Int32(starts[request + 1])
            count = end - start
            slot = Int64(conv_slots[request])
            fresh_value = Int32(fresh[request])
            rollback = cutlass.min(
                Int32(accepted[request]) - Int32(1), Int32(self.spec)
            )

            for part in cutlass.range_constexpr(2):
                channel = (Int32(part * self.key_heads) + key_head) * Int32(128) + tid
                state_base = slot * conv_slot_stride + Int64(channel) * Int64(
                    self.channel_stride
                )
                history = cute.make_rmem_tensor((self.history,), Float32)
                for position in cutlass.range_constexpr(self.history):
                    history[position] = Float32(0.0)
                    source_position = Int32(position) + rollback
                    if (
                        slot >= Int64(0)
                        and fresh_value == Int32(0)
                        and source_position >= Int32(0)
                        and source_position < Int32(self.capacity_positions)
                    ):
                        history[position] = Float32(
                            conv_state[
                                state_base
                                + Int64(source_position) * Int64(self.position_stride)
                            ]
                        )
                query = cute.make_rmem_tensor((self.nq,), Float32)
                for relative in cutlass.range_constexpr(self.nq):
                    query[relative] = Float32(0.0)
                    if relative < count:
                        query[relative] = Float32(
                            x[
                                Int64(start + relative) * Int64(self.x_stride)
                                + Int64(channel)
                            ]
                        )
                weights = cute.make_rmem_tensor((self.kernel_size,), Float32)
                for tap in cutlass.range_constexpr(self.kernel_size):
                    weights[tap] = Float32(
                        conv_weight[
                            Int64(channel) * Int64(self.kernel_size) + Int64(tap)
                        ]
                    )
                for relative in cutlass.range_constexpr(self.nq):
                    if relative < count:
                        accumulator = Float32(0.0)
                        for tap in cutlass.range_constexpr(self.kernel_size):
                            lag = self.kernel_size - 1 - tap
                            if cutlass.const_expr(relative >= lag):
                                accumulator = _fma(
                                    query[relative - lag], weights[tap], accumulator
                                )
                            elif cutlass.const_expr(self.history + relative >= lag):
                                accumulator = _fma(
                                    history[self.history + relative - lag],
                                    weights[tap],
                                    accumulator,
                                )
                        convolved = Float32(BFloat16(accumulator))
                        activated = Float32(
                            BFloat16(_mul(_sigmoid_triton(convolved), convolved))
                        )
                        if slot < Int64(0):
                            activated = Float32(0.0)
                        if cutlass.const_expr(relative < self.window):
                            vectors[part, relative, tid] = activated
                if slot >= Int64(0) and count > Int32(0):
                    for position in cutlass.range_constexpr(self.history):
                        value = Float32(0.0)
                        if cutlass.const_expr(position + 1 < self.history):
                            value = history[position + 1]
                        else:
                            value = query[position + 1 - self.history]
                        conv_state[
                            state_base + Int64(position) * Int64(self.position_stride)
                        ] = BFloat16(value)
                    for candidate in cutlass.range_constexpr(self.spec):
                        conv_state[
                            state_base
                            + Int64(self.history + candidate)
                            * Int64(self.position_stride)
                        ] = BFloat16(query[candidate + 1])

            cute.arch.sync_threads()

            source = Int64(indices[request.to(Int64) * index_stride])
            if source != Int64(self.null):
                for step in cutlass.range_constexpr((self.window + 3) // 4):
                    pos = warp + Int32(step * 4)
                    if pos < count:
                        qsum = Float32(0.0)
                        ksum = Float32(0.0)
                        for j in cutlass.range_constexpr(4):
                            k = lane + Int32(j * 32)
                            qv = Float32(vectors[0, pos, k])
                            kv = Float32(vectors[1, pos, k])
                            qsum += qv * qv
                            ksum += kv * kv
                        qinv = cute.math.rsqrt(
                            warp_reduce(qsum, _add) + Float32(1.0e-6), fastmath=False
                        )
                        kinv = cute.math.rsqrt(
                            warp_reduce(ksum, _add) + Float32(1.0e-6), fastmath=False
                        )
                        q_base = request.to(Int64) * q_norm_stride + (
                            key_head.to(Int64) * Int64(self.record_width) + Int64(pos)
                        ) * Int64(128)
                        keys_base = request.to(Int64) * keys_stride + (
                            key_head.to(Int64) * Int64(self.record_width) + Int64(pos)
                        ) * Int64(128)
                        for j in cutlass.range_constexpr(4):
                            k = lane + Int32(j * 32)
                            q_norm_out[q_base + k.to(Int64)] = (
                                Float32(vectors[0, pos, k]) * qinv * scale
                            )
                            keys_out[keys_base + k.to(Int64)] = (
                                Float32(vectors[1, pos, k]) * kinv
                            )


class _ScalarGdnVRecurrenceNormPdl:
    """Parallel-value-head V short convolution, scalar-GDN recurrence, and gated RMSNorm.

    Assigns independent CTA clusters (``block_v < 128``) or single CTAs
    (``block_v == 128``) to every ``(request, value_head)`` so all value heads
    stream FP32 recurrent state in parallel using coalesced 128-bit
    ``L2::evict_first`` loads while overlapping Q/K preparation via PDL.
    When ``block_v == 128``, iterating ``rows_per_thread`` value rows per thread
    keeps the CTA at 256 threads (avoiding the 64-register spill ceiling of
    1024-thread CTAs) while preserving exact per-lane FP32 accumulation order.
    """

    def __init__(
        self,
        query,
        conv,
        block_v,
        conv_strides,
        weight_type,
        norm_type,
        *,
        round_normalized: bool,
        record_width: int,
        use_pdl: bool,
        rows_per_thread: int = 1,
    ):
        self.key_heads = int(query.key_heads)
        self.value_heads = int(query.value_heads)
        self.group_size = self.value_heads // self.key_heads
        self.window = int(query.state_index_columns)
        self.record_width = int(record_width)
        self.block_v = int(block_v)
        self.rows_per_thread = int(rows_per_thread)
        if self.rows_per_thread < 1 or self.block_v % self.rows_per_thread != 0:
            raise ValueError(
                f"rows_per_thread ({self.rows_per_thread}) must divide block_v ({self.block_v})"
            )
        self.active_rows = self.block_v // self.rows_per_thread
        self.threads = self.active_rows * 8
        if self.threads < self.block_v or self.threads % 32 != 0:
            raise ValueError(
                f"invalid scalar-GDN CTA geometry: block_v={self.block_v}, "
                f"rows_per_thread={self.rows_per_thread}"
            )
        self.tiles = 128 // self.block_v
        self.null = query.null_state_index if query.null_state_index is not None else -1
        self.silu_gate = query.gate_activation == "silu"
        self.round_normalized = bool(round_normalized)
        self.spec = int(conv.max_speculative_tokens)
        self.nq = self.spec + 1
        self.history = int(conv.state_length)
        self.capacity_positions = int(conv.state_capacity)
        self.kernel_size = int(conv.kernel_size)
        self.x_stride = int(conv.input_row_stride)
        self.channel_stride, self.position_stride = conv_strides
        self.weight_type = weight_type
        self.norm_type = norm_type
        self.bf16_norm_weight = norm_type is BFloat16
        self.out_row_stride = self.value_heads * 128
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        a_in: cute.Pointer,
        b_in: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        delta_out: cute.Pointer,
        q_norm_in: cute.Pointer,
        keys_in: cute.Pointer,
        decay_out: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        delta_stride: Int64,
        q_norm_stride: Int64,
        keys_stride: Int64,
        decay_stride: Int64,
        a_row_stride: Int64,
        a_head_stride: Int64,
        b_row_stride: Int64,
        b_head_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        capacity: Int32,
        token_capacity: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            x,
            conv_weight,
            conv_slots,
            fresh,
            accepted,
            conv_state,
            a_in,
            b_in,
            a_log,
            dt_bias,
            state,
            starts,
            indices,
            live_seqs,
            live_tokens,
            output,
            z,
            norm_weight,
            delta_out,
            q_norm_in,
            keys_in,
            decay_out,
            conv_slot_stride,
            index_stride,
            state_stride,
            delta_stride,
            q_norm_stride,
            keys_stride,
            decay_stride,
            a_row_stride,
            a_head_stride,
            b_row_stride,
            b_head_stride,
            z_row_stride,
            z_head_stride,
            capacity,
            token_capacity,
            eps,
        )
        if cutlass.const_expr(self.tiles > 1):
            launch_call.launch(
                grid=(self.tiles, capacity * Int32(self.value_heads), 1),
                block=(self.threads, 1, 1),
                cluster=(self.tiles, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )
        else:
            launch_call.launch(
                grid=(1, capacity * Int32(self.value_heads), 1),
                block=(self.threads, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_slots: cute.Pointer,
        fresh: cute.Pointer,
        accepted: cute.Pointer,
        conv_state: cute.Pointer,
        a_in: cute.Pointer,
        b_in: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        starts: cute.Pointer,
        indices: cute.Pointer,
        live_seqs: cute.Pointer,
        live_tokens: cute.Pointer,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        delta_out: cute.Pointer,
        q_norm_in: cute.Pointer,
        keys_in: cute.Pointer,
        decay_out: cute.Pointer,
        conv_slot_stride: Int64,
        index_stride: Int64,
        state_stride: Int64,
        delta_stride: Int64,
        q_norm_stride: Int64,
        keys_stride: Int64,
        decay_stride: Int64,
        a_row_stride: Int64,
        a_head_stride: Int64,
        b_row_stride: Int64,
        b_head_stride: Int64,
        z_row_stride: Int64,
        z_head_stride: Int64,
        capacity: Int32,
        token_capacity: Int32,
        eps: Float32,
    ):
        tile_x, rh_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        tile = Int32(tile_x)
        rh = Int32(rh_x)
        request = rh // Int32(self.value_heads)
        head = rh % Int32(self.value_heads)
        key_head = head // Int32(self.group_size)
        tid = Int32(tid_x)
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        threads = self.threads
        warps = threads // 32
        key_lane = tid % Int32(8)
        local_row = tid // Int32(8)

        smem = cutlass.utils.SmemAllocator()
        conv_out = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.block_v * self.nq,)),
            byte_alignment=16,
        )
        vectors = smem.allocate_tensor(
            Float32,
            cute.make_layout((2, self.window, 128), stride=(self.window * 128, 128, 1)),
            byte_alignment=16,
        )
        decoded_all = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.window, 128), stride=(128, 1)),
            byte_alignment=16,
        )
        inverse_rms = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        scalar_decay = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )
        beta_val = smem.allocate_tensor(
            Float32, cute.make_layout((self.window,)), byte_alignment=16
        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        bounded_tokens = cutlass.max(
            Int32(0), cutlass.min(Int32(live_tokens[0]), token_capacity)
        )
        if request == Int32(0):
            token = bounded_tokens + tid // Int32(self.block_v)
            while token < token_capacity:
                off = (
                    Int64(token) * Int64(self.out_row_stride)
                    + head.to(Int64) * Int64(128)
                    + (tile * Int32(self.block_v) + tid % Int32(self.block_v)).to(Int64)
                )
                output[off] = BFloat16(0.0)
                token += Int32(threads // self.block_v)

        seqs = Int32(live_seqs[0])
        if request < seqs and request < capacity:
            start = Int32(starts[request])
            end = Int32(starts[request + 1])
            count = end - start
            if cutlass.const_expr(self.tiles > 1):
                # Peers' shared memory may be written only once every CTA of the cluster runs.
                # Overlap V conv and state/Q/K DRAM loads with cluster_arrive_relaxed -> cluster_wait.
                cute.arch.cluster_arrive_relaxed()
            source = Int64(indices[request.to(Int64) * index_stride])
            slot = Int64(conv_slots[request])
            fresh_value = Int32(fresh[request])
            rollback = cutlass.min(
                Int32(accepted[request]) - Int32(1), Int32(self.spec)
            )

            # 1. V short convolution (disjoint from Q/K channels).
            if tid < Int32(self.block_v):
                column = tile * Int32(self.block_v) + tid
                channel = (Int32(2 * self.key_heads) + head) * Int32(128) + column
                state_base = slot * conv_slot_stride + Int64(channel) * Int64(
                    self.channel_stride
                )
                history = cute.make_rmem_tensor((self.history,), Float32)
                for position in cutlass.range_constexpr(self.history):
                    history[position] = Float32(0.0)
                    source_position = Int32(position) + rollback
                    if (
                        slot >= Int64(0)
                        and fresh_value == Int32(0)
                        and source_position >= Int32(0)
                        and source_position < Int32(self.capacity_positions)
                    ):
                        history[position] = Float32(
                            conv_state[
                                state_base
                                + Int64(source_position) * Int64(self.position_stride)
                            ]
                        )
                query = cute.make_rmem_tensor((self.nq,), Float32)
                for relative in cutlass.range_constexpr(self.nq):
                    query[relative] = Float32(0.0)
                    if relative < count:
                        query[relative] = Float32(
                            x[
                                Int64(start + relative) * Int64(self.x_stride)
                                + Int64(channel)
                            ]
                        )
                weights = cute.make_rmem_tensor((self.kernel_size,), Float32)
                for tap in cutlass.range_constexpr(self.kernel_size):
                    weights[tap] = Float32(
                        conv_weight[
                            Int64(channel) * Int64(self.kernel_size) + Int64(tap)
                        ]
                    )
                for relative in cutlass.range_constexpr(self.nq):
                    if relative < count:
                        accumulator = Float32(0.0)
                        for tap in cutlass.range_constexpr(self.kernel_size):
                            lag = self.kernel_size - 1 - tap
                            if cutlass.const_expr(relative >= lag):
                                accumulator = _fma(
                                    query[relative - lag], weights[tap], accumulator
                                )
                            elif cutlass.const_expr(self.history + relative >= lag):
                                accumulator = _fma(
                                    history[self.history + relative - lag],
                                    weights[tap],
                                    accumulator,
                                )
                        convolved = Float32(BFloat16(accumulator))
                        activated = Float32(
                            BFloat16(_mul(_sigmoid_triton(convolved), convolved))
                        )
                        if slot < Int64(0):
                            activated = Float32(0.0)
                        conv_out[tid * Int32(self.nq) + Int32(relative)] = activated
                if slot >= Int64(0) and count > Int32(0):
                    for position in cutlass.range_constexpr(self.history):
                        value = Float32(0.0)
                        if cutlass.const_expr(position + 1 < self.history):
                            value = history[position + 1]
                        else:
                            value = query[position + 1 - self.history]
                        conv_state[
                            state_base + Int64(position) * Int64(self.position_stride)
                        ] = BFloat16(value)
                    for candidate in cutlass.range_constexpr(self.spec):
                        conv_state[
                            state_base
                            + Int64(self.history + candidate)
                            * Int64(self.position_stride)
                        ] = BFloat16(query[candidate + 1])

            # 2. Decay, beta, and coalesced 128-bit streaming FP32 state loads.
            s = cute.make_rmem_tensor((16,), Float32)
            state_head_addr = Int64(state.toint()) + (
                source * state_stride + head.to(Int64) * Int64(128 * 128)
            ) * Int64(4)
            state_l2_policy = create_l2_evict_first_policy()
            if source != Int64(self.null):
                if tid < Int32(self.window) and tid < count:
                    token = Int64(start + tid)
                    a_scale = cute.math.exp(Float32(a_log[head]), fastmath=False)
                    a_val = Float32(
                        a_in[token * a_row_stride + head.to(Int64) * a_head_stride]
                    ) + Float32(dt_bias[head])
                    softplus = a_val
                    if a_val <= Float32(20.0):
                        softplus = cute.math.log1p(
                            cute.math.exp(a_val, fastmath=False), fastmath=False
                        )
                    dec = cute.math.exp(-a_scale * softplus, fastmath=False)
                    scalar_decay[tid] = dec
                    bv = Float32(
                        b_in[token * b_row_stride + head.to(Int64) * b_head_stride]
                    )
                    beta_val[tid] = Float32(BFloat16(_sigmoid_triton(bv)))
                    if tile == Int32(0):
                        decay_off = (
                            request.to(Int64) * decay_stride
                            + head.to(Int64) * Int64(self.record_width)
                            + Int64(tid)
                        )
                        decay_out[decay_off] = dec
                row0 = tile * Int32(self.block_v) + local_row
                row0_addr = state_head_addr + row0.to(Int64) * Int64(128 * 4)
                for j in cutlass.range_constexpr(4):
                    word_vec = ld_global_nc_l2_hint_v4_u32(
                        row0_addr + Int64((j * 32 + key_lane * Int32(4)) * Int32(4)),
                        state_l2_policy,
                    )
                    for elem in cutlass.range_constexpr(4):
                        s[j * 4 + elem] = u32_as_f32(word_vec[elem])

            # 3. Load normalized Q and K produced by the Q/K kernel into shared memory.
            if source != Int64(self.null):
                q_base = Int64(q_norm_in.toint()) + (
                    request.to(Int64) * q_norm_stride
                    + key_head.to(Int64) * Int64(self.record_width) * Int64(128)
                ) * Int64(4)
                k_base = Int64(keys_in.toint()) + (
                    request.to(Int64) * keys_stride
                    + key_head.to(Int64) * Int64(self.record_width) * Int64(128)
                ) * Int64(4)
                vec_idx = tid
                total_vecs = count * Int32(32)
                while vec_idx < total_vecs:
                    p_idx = vec_idx // Int32(32)
                    col4 = (vec_idx % Int32(32)) * Int32(4)
                    byte_off = (Int64(p_idx) * Int64(128) + Int64(col4)) * Int64(4)
                    qw = ld_global_nc_v4_u32(q_base + byte_off)
                    kw = ld_global_nc_v4_u32(k_base + byte_off)
                    for elem in cutlass.range_constexpr(4):
                        vectors[0, p_idx, col4 + Int32(elem)] = u32_as_f32(qw[elem])
                        vectors[1, p_idx, col4 + Int32(elem)] = u32_as_f32(kw[elem])
                    vec_idx += Int32(threads)

            if cutlass.const_expr(self.tiles > 1):
                cute.arch.cluster_wait()
            cute.arch.sync_threads()

            # 4. Scalar-GDN recurrence (iterating rows_per_thread rows per thread).
            if source == Int64(self.null):
                for r in cutlass.range_constexpr(self.rows_per_thread):
                    row_r = (
                        tile * Int32(self.block_v)
                        + local_row
                        + Int32(r * self.active_rows)
                    )
                    for pos in cutlass.range_constexpr(self.window):
                        if pos < count and key_lane == Int32(0):
                            if cutlass.const_expr(self.tiles > 1):
                                for peer in cutlass.range_constexpr(self.tiles):
                                    _st_cluster(
                                        decoded_all.iterator + (pos * 128 + row_r),
                                        Int32(peer),
                                        Float32(0.0),
                                    )
                            else:
                                decoded_all[pos, row_r] = Float32(0.0)
            else:
                for r in cutlass.range_constexpr(self.rows_per_thread):
                    local_r = local_row + Int32(r * self.active_rows)
                    row_r = tile * Int32(self.block_v) + local_r
                    if cutlass.const_expr(r > 0):
                        row_addr = state_head_addr + row_r.to(Int64) * Int64(128 * 4)
                        for j in cutlass.range_constexpr(4):
                            word_vec = ld_global_nc_l2_hint_v4_u32(
                                row_addr
                                + Int64((j * 32 + key_lane * Int32(4)) * Int32(4)),
                                state_l2_policy,
                            )
                            for elem in cutlass.range_constexpr(4):
                                s[j * 4 + elem] = u32_as_f32(word_vec[elem])
                    for pos in cutlass.range_constexpr(self.window):
                        if pos < count:
                            val_pos = Float32(
                                conv_out[local_r * Int32(self.nq) + Int32(pos)]
                            )
                            dec = Float32(scalar_decay[pos])
                            b_pos = Float32(beta_val[pos])
                            dot = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                k0 = Int32(j * 32) + key_lane * Int32(4)
                                for elem in cutlass.range_constexpr(4):
                                    s_val = s[j * 4 + elem] * dec
                                    s[j * 4 + elem] = s_val
                                    dot += s_val * Float32(
                                        vectors[1, pos, k0 + Int32(elem)]
                                    )
                            dot = warp_reduce(dot, _add, 8)
                            delta = (val_pos - dot) * b_pos
                            decoded = Float32(0.0)
                            for j in cutlass.range_constexpr(4):
                                k0 = Int32(j * 32) + key_lane * Int32(4)
                                for elem in cutlass.range_constexpr(4):
                                    s_val = s[j * 4 + elem] + delta * Float32(
                                        vectors[1, pos, k0 + Int32(elem)]
                                    )
                                    s[j * 4 + elem] = s_val
                                    decoded += s_val * Float32(
                                        vectors[0, pos, k0 + Int32(elem)]
                                    )
                            decoded = warp_reduce(decoded, _add, 8)
                            if key_lane == Int32(0):
                                rounded = Float32(BFloat16(decoded))
                                if cutlass.const_expr(self.tiles > 1):
                                    for peer in cutlass.range_constexpr(self.tiles):
                                        _st_cluster(
                                            decoded_all.iterator + (pos * 128 + row_r),
                                            Int32(peer),
                                            rounded,
                                        )
                                else:
                                    decoded_all[pos, row_r] = rounded
                                record = (
                                    request.to(Int64) * delta_stride
                                    + (
                                        head.to(Int64) * Int64(self.record_width)
                                        + Int64(pos)
                                    )
                                    * Int64(128)
                                    + row_r.to(Int64)
                                )
                                delta_out[record] = delta

            # 5. Overlap z DRAM load with cluster/block barrier -> Gated RMSNorm.
            if cutlass.const_expr(self.tiles > 1):
                cute.arch.cluster_arrive()
            norm_pos = key_lane
            gate_inputs = cute.make_rmem_tensor((self.rows_per_thread,), Float32)
            for r in cutlass.range_constexpr(self.rows_per_thread):
                gate_inputs[r] = Float32(0.0)
                if norm_pos < count:
                    row_r = (
                        tile * Int32(self.block_v)
                        + local_row
                        + Int32(r * self.active_rows)
                    )
                    gate_inputs[r] = Float32(
                        z[
                            Int64(start + norm_pos) * z_row_stride
                            + head.to(Int64) * z_head_stride
                            + row_r.to(Int64)
                        ]
                    )
            if cutlass.const_expr(self.tiles > 1):
                cute.arch.cluster_wait()
            else:
                cute.arch.sync_threads()

            for step in cutlass.range_constexpr((self.window + warps - 1) // warps):
                pos = warp + Int32(step * warps)
                if pos < count:
                    sums = cute.make_rmem_tensor((4,), Float32)
                    for w in cutlass.range_constexpr(4):
                        value = Float32(decoded_all[pos, Int32(w * 32) + lane])
                        square = _mul(value, value)
                        for level in cutlass.range_constexpr(5):
                            square = _addrn(
                                square,
                                cute.arch.shuffle_sync_bfly(square, offset=16 >> level),
                            )
                        sums[w] = square
                    total = _addrn(_addrn(sums[0], sums[2]), _addrn(sums[1], sums[3]))
                    if lane == Int32(0):
                        inverse_rms[pos] = _rsqrt_ftz(
                            _addrn(eps, _div_full(total, Float32(128.0)))
                        )
            cute.arch.sync_threads()
            if norm_pos < count:
                token = Int64(start + norm_pos)
                inv_r = Float32(inverse_rms[norm_pos])
                for r in cutlass.range_constexpr(self.rows_per_thread):
                    row_r = (
                        tile * Int32(self.block_v)
                        + local_row
                        + Int32(r * self.active_rows)
                    )
                    norm_value = Float32(norm_weight[row_r])
                    normalized = _mul(inv_r, Float32(decoded_all[norm_pos, row_r]))
                    if cutlass.const_expr(self.round_normalized):
                        normalized = Float32(BFloat16(normalized))
                        if cutlass.const_expr(self.bf16_norm_weight):
                            weighted = Float32(BFloat16(_mul(normalized, norm_value)))
                        else:
                            weighted = _mul(normalized, norm_value)
                    else:
                        weighted = _mul(normalized, norm_value)
                    gate_input = gate_inputs[r]
                    gate_act = _sigmoid_triton(gate_input)
                    if cutlass.const_expr(self.silu_gate):
                        gate_act = _mul(gate_input, gate_act)
                    off = (
                        token * Int64(self.out_row_stride)
                        + head.to(Int64) * Int64(128)
                        + row_r.to(Int64)
                    )
                    output[off] = BFloat16(_mul(weighted, gate_act))


@dataclass(frozen=True)
class _ScalarGdnParallelLaunches:
    qk: object
    v: object
    block_v: int


def _use_parallel_scalar_gdn(query) -> bool:
    return int(query.value_heads) > int(query.key_heads)


def _parallel_scalar_gdn_cluster_supported(
    device: int | torch.device | str | None,
) -> bool:
    if device is None:
        return True
    if get_sm_version(device) < 90:
        return False
    if _is_offline_compile_worker():
        return True
    return device_cluster_launch_supported(device)


def _parallel_scalar_gdn_block_v(
    query,
    active_sms: int | None,
    *,
    cluster_supported: bool = True,
) -> int:
    if (
        cluster_supported
        and int(query.max_seqs) <= 1
        and (active_sms is None or active_sms >= 4)
    ):
        return 32
    return 128


def _parallel_scalar_gdn_rows_per_thread(block_v: int) -> int:
    """Return sequential rows per thread for ``_ScalarGdnVRecurrenceNormPdl``."""
    return 4 if int(block_v) == 128 else 1


def _scalars(scale, lower_bound, eps, *, decay_mode="kda"):
    import math

    scale = float(128**-0.5 if scale is None else scale)
    eps = float(eps)
    if decay_mode == "scalar_gdn":
        if not (math.isfinite(scale) and scale > 0 and math.isfinite(eps) and eps > 0):
            raise ValueError(
                "fused scalar-GDN verify requires finite positive scale and eps"
            )
        return scale, None, eps
    lower_bound = float(lower_bound)
    if not (
        math.isfinite(scale)
        and scale > 0
        and math.isfinite(eps)
        and eps > 0
        and math.isfinite(lower_bound)
        and lower_bound < 0
    ):
        raise ValueError(
            "fused KDA verify requires finite positive scale/eps and a finite negative lower bound"
        )
    return scale, lower_bound, eps


def _shared_metadata(binding, conv):
    for name in ("query_start_loc", "num_accepted_tokens", "num_seqs", "num_tokens"):
        left, right = getattr(binding, name), getattr(conv, name)
        if (
            left.data_ptr() != right.data_ptr()
            or left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
            or left.stride() != right.stride()
        ):
            raise ValueError(
                f"fused KDA verify requires shared convolution/recovery {name}"
            )


_RECURRENCE_SEMANTICS = (
    "gate_activation",
    "qk_l2norm",
    "state_dtype",
    "key_heads",
    "value_heads",
    "state_index_columns",
    "null_state_index",
    "recover_speculative_state",
)
_CONVOLUTION_SEMANTICS = (
    "mode",
    "channels",
    "kernel_size",
    "dilation",
    "max_speculative_tokens",
    "round_before_silu",
    "bias_dtype",
)


def _check_dynamic_plan(operands, component, expected):
    """An optional attached plan must agree with the prepared operator's semantics."""
    from b12x.preparation.types import require_prepared

    plan = getattr(operands, "plan", None)
    if plan is None:
        return
    query = require_prepared(plan, component).query
    for name, value in expected:
        if getattr(query, name) != value:
            raise ValueError(
                f"fused KDA {component} plan has incompatible semantics: {name}"
            )


def _operands(binding, conv):
    return (
        conv.x,
        conv.conv_weight,
        conv.state_slot_ids,
        conv.state_is_fresh.view(torch.uint8),
        conv.num_accepted_tokens,
        conv.conv_state,
        binding.raw_g,
        binding.raw_beta,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.query_start_loc,
        binding.state_indices,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        binding.z,
        binding.norm_weight,
        binding.correction_cache,
        binding.kg_cache,
    )


_OPERAND_NAMES = (
    "x",
    "conv_weight",
    "state_slot_ids",
    "state_is_fresh",
    "num_accepted_tokens",
    "conv_state",
    "raw_g",
    "raw_beta",
    "A_log",
    "dt_bias",
    "recurrent_state",
    "query_start_loc",
    "state_indices",
    "num_seqs",
    "num_tokens",
    "output",
    "z",
    "norm_weight",
    "correction_cache",
    "kg_cache",
)
# These strides are launch arguments; all other strides are compiled constants.
_RUNTIME_STRIDES = {
    "conv_state": (0,),
    "raw_beta": (0, 1),
    "recurrent_state": (0,),
    "state_indices": (0,),
    "z": (0, 1),
    "correction_cache": (0,),
    "kg_cache": (0,),
}


_SCALAR_GDN_OPERAND_NAMES = (
    "x",
    "conv_weight",
    "state_slot_ids",
    "state_is_fresh",
    "num_accepted_tokens",
    "conv_state",
    "a",
    "b",
    "A_log",
    "dt_bias",
    "recurrent_state",
    "query_start_loc",
    "state_indices",
    "num_seqs",
    "num_tokens",
    "output",
    "z",
    "norm_weight",
    "delta_cache",
    "keys_cache",
    "decay_cache",
)
_SCALAR_GDN_RUNTIME_STRIDES = {
    "conv_state": (0,),
    "a": (0, 1),
    "b": (0, 1),
    "recurrent_state": (0,),
    "state_indices": (0,),
    "z": (0, 1),
    "delta_cache": (0,),
    "keys_cache": (0,),
    "decay_cache": (0,),
}


def _scalar_gdn_operands(binding, conv):
    return (
        conv.x,
        conv.conv_weight,
        conv.state_slot_ids,
        conv.state_is_fresh.view(torch.uint8),
        conv.num_accepted_tokens,
        conv.conv_state,
        binding.a,
        binding.b,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.query_start_loc,
        binding.state_indices,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        binding.z,
        binding.norm_weight,
        binding.delta_cache,
        binding.keys_cache,
        binding.decay_cache,
    )


def _check_operands(
    tensors, specifications, *, operand_names=_OPERAND_NAMES, mutable=None, paged=None
):
    import math

    from ._impl import _overlaps, _paged_overlaps

    if paged is None:
        paged = {"conv_state", "recurrent_state", "correction_cache", "kg_cache"}
    if mutable is None:
        mutable = {"conv_state", "output", "correction_cache", "kg_cache"}
    for name, tensor, (shape, dtype, device, strides) in zip(
        operand_names, tensors, specifications, strict=True
    ):
        if tensor.dtype != dtype:
            raise TypeError(f"fused KDA {name} must have prepared dtype {dtype}")
        if tensor.shape != shape or tensor.device != device:
            raise ValueError(
                f"fused KDA {name} must have prepared shape {shape} on {device}"
            )
        if any(
            expected is not None and actual != expected
            for actual, expected in zip(tensor.stride(), strides, strict=True)
        ):
            raise ValueError(f"fused KDA {name} differs from its compiled strides")
        if name in paged and tensor.stride(0) < math.prod(tensor.shape[1:]):
            raise ValueError(f"fused KDA {name} state slots must not overlap")
    for index, (left_name, left) in enumerate(zip(operand_names, tensors, strict=True)):
        for right_name, right in zip(
            operand_names[index + 1 :], tensors[index + 1 :], strict=True
        ):
            if left_name not in mutable and right_name not in mutable:
                continue
            overlaps = (
                _paged_overlaps
                if left_name in paged and right_name in paged
                else _overlaps
            )
            if overlaps(left, right):
                raise ValueError(
                    f"fused KDA operands {left_name} and {right_name} must not overlap"
                )


class FusedVerifyBinding:
    """A prepared fused verify binding with static or caller-owned dynamic operands."""

    def __init__(
        self,
        binding,
        conv,
        launch,
        args,
        build_args,
        device,
        *,
        decay_mode="kda",
    ):
        self.binding, self.conv, self._launch, self._args = binding, conv, launch, args
        self._build_args = build_args
        self.device = device
        self.decay_mode = decay_mode

    def _invoke(self, args, scale, lower_bound, eps):
        stream = current_cuda_stream()
        if isinstance(self._launch, _ScalarGdnParallelLaunches):
            qk_args, v_args = args
            self._launch.qk(*qk_args, scale, stream)
            self._launch.v(*v_args, eps, stream)
        elif self.decay_mode == "scalar_gdn":
            self._launch(*args, scale, eps, stream)
        else:
            self._launch(*args, scale, lower_bound, eps, stream)

    def run(self, *, scale, lower_bound, eps):
        scale, lower_bound, eps = _scalars(
            scale, lower_bound, eps, decay_mode=self.decay_mode
        )
        if self._args is None:
            raise ValueError(
                "this fused verify retains no preparation examples; use run_dynamic"
            )
        with torch.cuda.device(self.device):
            self._invoke(self._args, scale, lower_bound, eps)

    def run_dynamic(self, binding, conv, *, scale, lower_bound=-5.0, eps=1e-6):
        """Launch with fresh caller-owned tensors; no preparation pointers are retained."""
        scale, lower_bound, eps = _scalars(
            scale, lower_bound, eps, decay_mode=self.decay_mode
        )
        args = self._build_args(binding, conv)
        with torch.cuda.device(self.device):
            self._invoke(args, scale, lower_bound, eps)


def _fused_verify_context_key(
    query_payload,
    cq_payload,
    block_v,
    conv_strides,
    weight_dtype_name,
    norm_dtype_name,
    device_ordinal,
    decay_mode="kda",
    round_normalized=False,
    record_width=0,
    cluster_supported=None,
):
    del (
        query_payload,
        cq_payload,
        block_v,
        conv_strides,
        weight_dtype_name,
        norm_dtype_name,
        round_normalized,
        record_width,
    )
    if decay_mode != "scalar_gdn":
        return ()
    ordinal = int(device_ordinal)
    eff_cluster_supported = (
        _parallel_scalar_gdn_cluster_supported(ordinal)
        if cluster_supported is None
        else bool(cluster_supported)
    )
    return (
        int(get_active_sm_count(ordinal)),
        bool(eff_cluster_supported),
    )


@program_cache(scope="preparation", context_key=_fused_verify_context_key)
def _compile_fused_verify(
    query_payload: dict[str, object],
    cq_payload: dict[str, object],
    block_v: int,
    conv_strides: tuple[int, int],
    weight_dtype_name: str,
    norm_dtype_name: str,
    device_ordinal: int,
    decay_mode: str = "kda",
    round_normalized: bool = False,
    record_width: int = 0,
    cluster_supported: bool | None = None,
):
    """Importable compile factory for ``plan_kda_fused_verify`` (runs in CompilePool)."""
    from b12x._lib.compile_plan import attach_programs
    from b12x.sequence.gdn_decode._tuning import GdnQuery
    from b12x.sequence.short_conv._tuning import ShortConvQuery

    query = GdnQuery(**dict(query_payload))
    cq = ShortConvQuery(**dict(cq_payload))
    weight_torch = getattr(torch, weight_dtype_name)
    norm_torch = getattr(torch, norm_dtype_name)
    weight_type = _numeric_type(weight_torch)
    norm_type = _numeric_type(norm_torch)
    a_type = _numeric_type(getattr(torch, query.a_log_dtype))
    bias_type = _numeric_type(getattr(torch, query.dt_bias_dtype))
    index_type = _numeric_type(getattr(torch, query.state_indices_dtype))
    if decay_mode == "scalar_gdn":
        eff_record_width = (
            query.state_index_columns if not record_width else int(record_width)
        )
        vtypes = (
            BFloat16,
            weight_type,
            Int64,
            Uint8,
            Int32,
            BFloat16,
            BFloat16,
            BFloat16,
            a_type,
            bias_type,
            Float32,
            Int32,
            index_type,
            Int32,
            Int32,
            BFloat16,
            BFloat16,
            norm_type,
            Float32,
            Float32,
            Float32,
        )
        if _use_parallel_scalar_gdn(query):
            ordinal = int(device_ordinal)
            active_sms = get_active_sm_count(ordinal)
            eff_cluster_supported = (
                _parallel_scalar_gdn_cluster_supported(ordinal)
                if cluster_supported is None
                else bool(cluster_supported)
            )
            eff_block_v = _parallel_scalar_gdn_block_v(
                query, active_sms, cluster_supported=eff_cluster_supported
            )
            use_pdl = get_sm_version(ordinal) >= 90
            qk_types = (
                BFloat16,
                weight_type,
                Int64,
                Uint8,
                Int32,
                BFloat16,
                Int32,
                index_type,
                Int32,
                Float32,
                Float32,
            )
            v_types = (*vtypes[:19], Float32, Float32, Float32)
            base_key = (
                "scalar_gdn_parallel",
                query.key_heads,
                query.value_heads,
                query.state_index_columns,
                eff_record_width,
                int(eff_block_v),
                bool(use_pdl),
                query.null_state_index,
                query.gate_activation,
                bool(round_normalized),
                cq.max_speculative_tokens,
                cq.input_row_stride,
                tuple(int(s) for s in conv_strides),
                str(weight_torch),
                str(norm_torch),
                query.a_log_dtype,
                query.dt_bias_dtype,
                query.state_indices_dtype,
            )
            with torch.cuda.device(int(device_ordinal)):
                qk_kernel = _ScalarGdnQkConvNormPdl(
                    query,
                    cq,
                    tuple(int(s) for s in conv_strides),
                    weight_type,
                    record_width=eff_record_width,
                    use_pdl=use_pdl,
                )
                launch_qk = b12x_compile(
                    qk_kernel,
                    *(_fake_pointer(t) for t in qk_types),
                    *(Int64(1) for _ in range(4)),
                    Int32(1),
                    Float32(1.0),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "sequence.gdn_decode.scalar_gdn_fused_verify_qk",
                        2,
                        base_key,
                    ),
                )
                v_rows_per_thread = _parallel_scalar_gdn_rows_per_thread(
                    int(eff_block_v)
                )
                v_kernel = _ScalarGdnVRecurrenceNormPdl(
                    query,
                    cq,
                    int(eff_block_v),
                    tuple(int(s) for s in conv_strides),
                    weight_type,
                    norm_type,
                    round_normalized=bool(round_normalized),
                    record_width=eff_record_width,
                    use_pdl=use_pdl,
                    rows_per_thread=v_rows_per_thread,
                )
                launch_v = b12x_compile(
                    v_kernel,
                    *(_fake_pointer(t) for t in v_types),
                    *(Int64(1) for _ in range(13)),
                    Int32(1),
                    Int32(1),
                    Float32(1e-6),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "sequence.gdn_decode.scalar_gdn_fused_verify_v",
                        4,
                        (*base_key, int(v_rows_per_thread)),
                    ),
                )
            launches = _ScalarGdnParallelLaunches(
                qk=launch_qk, v=launch_v, block_v=int(eff_block_v)
            )
            return attach_programs(launches, launch_qk, launch_v)
        key = (
            "scalar_gdn",
            query.key_heads,
            query.value_heads,
            query.state_index_columns,
            eff_record_width,
            int(block_v),
            query.null_state_index,
            query.gate_activation,
            bool(round_normalized),
            cq.max_speculative_tokens,
            cq.input_row_stride,
            tuple(int(s) for s in conv_strides),
            str(weight_torch),
            str(norm_torch),
            query.a_log_dtype,
            query.dt_bias_dtype,
            query.state_indices_dtype,
        )
        with torch.cuda.device(int(device_ordinal)):
            kernel = _ScalarGdnFusedVerify(
                query,
                cq,
                int(block_v),
                tuple(int(s) for s in conv_strides),
                weight_type,
                norm_type,
                round_normalized=bool(round_normalized),
                record_width=eff_record_width,
            )
            launch = b12x_compile(
                kernel,
                *(_fake_pointer(t) for t in vtypes),
                *(Int64(1) for _ in range(12)),
                Int32(1),
                Int32(1),
                Float32(1.0),
                Float32(1e-6),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_decode.scalar_gdn_fused_verify", 4, key
                ),
            )
        return attach_programs(launch, launch)
    vtypes = (
        BFloat16,
        weight_type,
        Int64,
        Uint8,
        Int32,
        BFloat16,
        BFloat16,
        BFloat16,
        a_type,
        bias_type,
        Float32,
        Int32,
        index_type,
        Int32,
        Int32,
        BFloat16,
        BFloat16,
        norm_type,
        Float32,
        BFloat16,
    )
    strides = (*query.kda_strides[:6], 0, *query.kda_strides[7:])
    key = (
        query.value_heads,
        query.state_index_columns,
        int(block_v),
        query.null_state_index,
        cq.max_speculative_tokens,
        cq.input_row_stride,
        tuple(int(s) for s in conv_strides),
        str(weight_torch),
        str(norm_torch),
        query.a_log_dtype,
        query.dt_bias_dtype,
        query.state_indices_dtype,
        strides,
    )
    with torch.cuda.device(int(device_ordinal)):
        kernel = _FusedVerify(
            query,
            cq,
            int(block_v),
            tuple(int(s) for s in conv_strides),
            weight_type,
            norm_type,
        )
        launch = b12x_compile(
            kernel,
            *(_fake_pointer(t) for t in vtypes),
            *(Int64(1) for _ in range(9)),
            Int32(1),
            Int32(1),
            Float32(1.0),
            Float32(-5.0),
            Float32(1e-6),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdn_decode.kda_fused_verify", 4, key
            ),
        )
    return attach_programs(launch, launch)


from ._tuning import KdaFusedVerifyQuery


@dataclass(frozen=True)
class _PreparedKdaFusedVerifyState:
    query: KdaFusedVerifyQuery
    launch: object
    device: torch.device


_KDA_FUSED_VERIFY_CONTRACT = None


def _kda_fused_verify_contract():
    global _KDA_FUSED_VERIFY_CONTRACT
    if _KDA_FUSED_VERIFY_CONTRACT is None:
        from b12x.preparation import make_fixed_contract

        _KDA_FUSED_VERIFY_CONTRACT = make_fixed_contract(
            component_id="sequence.kda_fused_verify",
            query_type=KdaFusedVerifyQuery,
            backend="cutedsl",
        )
    return _KDA_FUSED_VERIFY_CONTRACT


def _query_is_kda(query) -> bool:
    is_kda = getattr(query, "is_kda", None)
    if is_kda is not None:
        return bool(is_kda)
    return query.key_heads == query.value_heads


def plan_kda_fused_verify(
    recurrence_plan,
    conv_plan,
    *,
    conv_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    block_v: int = 32,
    dependencies: tuple[str, ...] = (),
    decay_mode: str = "kda",
    round_normalized: bool = False,
    record_width: int | None = None,
):
    """Declare a first-class PreparationSession Plan for fused KDA or scalar-GDN verification.

    Compiling the fused CuTe kernel runs through ``PreparationSession`` and
    ``CompilePool`` rather than eagerly in a finalizer. Pass the prepared plan
    to ``prepare_kda_fused_verify(..., plan=fused_plan)``.
    """
    from b12x._lib.compile_plan import attach_programs, load_programs
    from b12x._lib.compile_pool import CompileJob
    from b12x._lib.scratch import ScratchBufferSpec
    from b12x.preparation import MemoryRequirements
    from b12x.preparation.types import custom_plan
    from ._tuning import GdnQuery, TUNING as GDN_TUNING

    if decay_mode not in ("kda", "scalar_gdn"):
        raise ValueError(f"unsupported fused verify decay_mode: {decay_mode!r}")
    if isinstance(recurrence_plan, GdnQuery):
        query = recurrence_plan
        query_dict = GDN_TUNING.encode_query(query)
    else:
        query = recurrence_plan.query
        query_dict = recurrence_plan.contract.encode_query(query)
    cq = conv_plan.query
    block_v = int(block_v)
    if decay_mode == "kda":
        if not query.recover_speculative_state:
            raise ValueError("fused KDA verify requires recover_speculative_state")
        if (
            not _query_is_kda(query)
            or block_v not in (16, 32)
            or query.value_heads != query.key_heads
        ):
            raise ValueError(
                "fused KDA verify requires recurrent_block_v 16 or 32 and KDA heads"
            )
        expected_channels = 3 * query.value_heads * 128
        eff_record_width = 0
    else:
        if query.recover_speculative_state:
            raise ValueError(
                "fused scalar-GDN verify requires a scalar-GDN recurrence plan"
            )
        if (
            block_v not in (16, 32)
            or query.value_heads % query.key_heads != 0
            or query.state_dtype != "float32"
            or not query.qk_l2norm
            or query.gate_activation not in ("sigmoid", "silu")
        ):
            raise ValueError(
                "fused scalar-GDN verify requires block_v 16/32, divisible head counts, FP32 state, Q/K norm, and sigmoid/silu gate"
            )
        expected_channels = (2 * query.key_heads + query.value_heads) * 128
        eff_record_width = (
            query.state_index_columns if record_width is None else int(record_width)
        )
        if not query.state_index_columns <= eff_record_width <= 16:
            raise ValueError(
                "fused scalar-GDN verify requires record_width in [window, 16]"
            )
    if (
        cq.mode != "decode"
        or cq.max_speculative_tokens < 1
        or cq.kernel_size != 4
        or cq.dilation != 1
    ):
        raise ValueError(
            "fused KDA verify requires speculative decode convolution, kernel 4, dilation 1"
        )
    if cq.channels != expected_channels or not cq.round_before_silu:
        raise ValueError(
            f"fused verify requires {expected_channels} channels and BF16 rounding"
        )
    query_max_seqs = getattr(query, "max_seqs", None)
    conv_max_seqs = getattr(cq, "max_seqs", None)
    if query_max_seqs is not None and conv_max_seqs is not None:
        if int(query_max_seqs) != int(conv_max_seqs):
            raise ValueError(
                "fused KDA verify requires matching request capacity between recurrence and conv plans"
            )
    elif decay_mode == "scalar_gdn":
        raise ValueError(
            "fused scalar-GDN verify requires max_seqs on both recurrence and conv plans"
        )
    if query.state_index_columns > 8:
        raise ValueError(
            "fused KDA verify requires a verify window of at most 8 tokens"
        )
    if cq.max_speculative_tokens + 1 < query.state_index_columns:
        raise ValueError(
            "fused KDA verify requires a conv window covering the verify window"
        )
    if conv_weight.stride() != (cq.kernel_size, 1) or norm_weight.stride() != (1,):
        raise ValueError("fused KDA verify requires contiguous conv and norm weights")
    conv_strides = (int(conv_state.stride(1)), int(conv_state.stride(2)))
    weight_dtype_name = str(conv_weight.dtype).removeprefix("torch.")
    norm_dtype_name = str(norm_weight.dtype).removeprefix("torch.")
    _numeric_type(conv_weight.dtype)
    _numeric_type(norm_weight.dtype)
    cq_dict = conv_plan.contract.encode_query(cq)
    fused_query = KdaFusedVerifyQuery(
        query_payload=tuple(sorted(query_dict.items())),
        cq_payload=tuple(sorted(cq_dict.items())),
        block_v=block_v,
        conv_strides=conv_strides,
        weight_dtype=weight_dtype_name,
        norm_dtype=norm_dtype_name,
        decay_mode=decay_mode,
        round_normalized=bool(round_normalized),
        record_width=eff_record_width,
    )
    contract = _kda_fused_verify_contract()
    device = conv_state.device

    def _resolve_cluster_supported(detected_device) -> bool | None:
        if (
            decay_mode != "scalar_gdn"
            or detected_device is None
            or detected_device.ordinal is None
        ):
            return None
        return _parallel_scalar_gdn_cluster_supported(detected_device.ordinal)

    def compile_jobs(_config, detected_device):
        return (
            CompileJob.create(
                "b12x.sequence.gdn_decode._fused_verify:_compile_fused_verify",
                query_dict,
                cq_dict,
                block_v,
                conv_strides,
                weight_dtype_name,
                norm_dtype_name,
                CompileJob.DEVICE_ORDINAL,
                decay_mode=decay_mode,
                round_normalized=bool(round_normalized),
                record_width=eff_record_width,
                cluster_supported=_resolve_cluster_supported(detected_device),
            ),
        )

    def memory_requirements(_config, detected_device):
        if decay_mode == "scalar_gdn" and _use_parallel_scalar_gdn(query):
            target_device = (
                torch.device("cuda", detected_device.ordinal)
                if detected_device is not None and detected_device.ordinal is not None
                else device
            )
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="q_norm_scratch",
                        shape=(
                            int(query.max_seqs),
                            int(query.key_heads),
                            int(eff_record_width),
                            128,
                        ),
                        dtype=torch.float32,
                        device=target_device,
                    ),
                )
            )
        return MemoryRequirements()

    def materialize(_selection, detected_device):
        launch = _compile_fused_verify(
            query_dict,
            cq_dict,
            block_v,
            conv_strides,
            weight_dtype_name,
            norm_dtype_name,
            detected_device.ordinal,
            decay_mode=decay_mode,
            round_normalized=bool(round_normalized),
            record_width=eff_record_width,
            cluster_supported=_resolve_cluster_supported(detected_device),
        )
        load_programs(launch)
        state = _PreparedKdaFusedVerifyState(
            query=fused_query,
            launch=launch,
            device=torch.device("cuda", detected_device.ordinal),
        )
        return attach_programs(state, launch)

    return custom_plan(
        contract=contract,
        query=fused_query,
        device=device,
        dependencies=tuple(dependencies),
        compile_jobs=compile_jobs,
        memory_requirements=memory_requirements,
        materialize=materialize,
    )


def _prepare_scalar_gdn(
    binding,
    conv,
    *,
    retain_examples=True,
    plan=None,
    round_normalized=False,
    block_v=32,
):
    from b12x.preparation.types import require_prepared
    from ._tuning import GdnQuery
    from b12x.sequence.short_conv._tuning import ShortConvQuery

    if plan is not None:
        prepared_fused = require_prepared(
            plan, "sequence.kda_fused_verify", binding.output.device
        )
        if prepared_fused.query.decay_mode != "scalar_gdn":
            raise ValueError("prepared fused verify plan is not scalar_gdn")
        query = GdnQuery(**dict(prepared_fused.query.query_payload))
        cq = ShortConvQuery(**dict(prepared_fused.query.cq_payload))
        block_v = prepared_fused.query.block_v
        round_normalized = prepared_fused.query.round_normalized
        record_width = prepared_fused.query.record_width
        launch = prepared_fused.launch
    else:
        query = getattr(binding, "query", None)
        if query is None:
            query = require_prepared(binding.plan, "attention.gdn").query
        cq = getattr(conv, "query", None)
        if cq is None:
            cq = require_prepared(conv.plan, "sequence.short_conv").query
        record_width = int(binding.delta_cache.shape[2])
        launch = None

    use_parallel = _use_parallel_scalar_gdn(query)
    active_sms = None
    cluster_supported = True
    if (
        isinstance(binding.output, torch.Tensor)
        and binding.output.device.type == "cuda"
    ):
        active_sms = get_active_sm_count(binding.output.device)
        cluster_supported = _parallel_scalar_gdn_cluster_supported(
            binding.output.device
        )
    if use_parallel:
        eff_block_v = (
            launch.block_v
            if isinstance(launch, _ScalarGdnParallelLaunches)
            else _parallel_scalar_gdn_block_v(
                query, active_sms, cluster_supported=cluster_supported
            )
        )
    else:
        eff_block_v = int(block_v)
    tiles = 128 // int(eff_block_v)
    if tiles > 1 and not cluster_supported:
        raise ValueError(
            f"fused scalar-GDN verify requires hardware cluster launch support for cluster size {tiles}"
        )
    if active_sms is not None and active_sms < tiles:
        if not use_parallel and plan is None and int(block_v) == 16 and active_sms >= 4:
            block_v = 32
            eff_block_v = 32
            tiles = 4
        else:
            raise ValueError(
                f"fused scalar-GDN verify requires active SM count ({active_sms}) >= cluster size ({tiles})"
            )
    if query.recover_speculative_state:
        raise ValueError(
            "fused scalar-GDN verify requires a scalar-GDN recurrence plan"
        )
    if (
        block_v not in (16, 32)
        or query.value_heads % query.key_heads != 0
        or query.state_dtype != "float32"
        or not query.qk_l2norm
        or query.gate_activation not in ("sigmoid", "silu")
    ):
        raise ValueError(
            "fused scalar-GDN verify requires block_v 16/32, divisible heads, FP32 state, Q/K norm, and sigmoid/silu gate"
        )
    if (
        cq.mode != "decode"
        or cq.max_speculative_tokens < 1
        or cq.kernel_size != 4
        or cq.dilation != 1
    ):
        raise ValueError(
            "fused scalar-GDN verify requires speculative decode convolution, kernel 4, dilation 1"
        )
    expected_channels = (2 * query.key_heads + query.value_heads) * 128
    if (
        cq.channels != expected_channels
        or not cq.round_before_silu
        or getattr(conv, "conv_bias", None) is not None
    ):
        raise ValueError(
            f"fused scalar-GDN verify requires {expected_channels} channels, BF16 rounding, no bias"
        )
    if (
        query.state_index_columns > 8
        or not query.state_index_columns <= record_width <= 16
    ):
        raise ValueError(
            "fused scalar-GDN verify requires window <= 8 and record_width in [window, 16]"
        )
    if cq.max_speculative_tokens + 1 < query.state_index_columns:
        raise ValueError(
            "fused scalar-GDN verify requires a conv window covering the verify window"
        )
    _shared_metadata(binding, conv)
    if conv.x.stride() != (cq.input_row_stride, 1):
        raise ValueError(
            "fused scalar-GDN preparation input strides differ from the convolution plan"
        )
    for name, dtype in (
        ("A_log", query.a_log_dtype),
        ("dt_bias", query.dt_bias_dtype),
        ("state_indices", query.state_indices_dtype),
    ):
        if getattr(binding, name).dtype != getattr(torch, dtype):
            raise ValueError(
                f"fused scalar-GDN {name} dtype differs from the selected recurrence plan"
            )
    if (
        binding.z.stride(2) != 1
        or binding.output.stride() != (query.value_heads * 128, 128, 1)
        or binding.recurrent_state.stride()[1:] != (128 * 128, 128, 1)
        or binding.delta_cache.stride()[1:] != (record_width * 128, 128, 1)
        or binding.keys_cache.stride()[1:] != (record_width * 128, 128, 1)
        or binding.decay_cache.stride()[1:] != (record_width, 1)
    ):
        raise ValueError(
            "fused scalar-GDN verify requires contiguous inner dimensions for output, state, and records"
        )
    if conv.conv_weight.stride() != (
        cq.kernel_size,
        1,
    ) or binding.norm_weight.stride() != (1,):
        raise ValueError(
            "fused scalar-GDN verify requires contiguous conv and norm weights"
        )
    capacity = binding.state_indices.shape[0]
    if (
        cq.max_seqs != capacity
        or binding.num_accepted_tokens.data_ptr() != conv.num_accepted_tokens.data_ptr()
    ):
        raise ValueError(
            "fused scalar-GDN verify requires one request capacity and shared accepted counts"
        )
    conv_strides = (conv.conv_state.stride(1), conv.conv_state.stride(2))
    weight_type = _numeric_type(conv.conv_weight.dtype)
    norm_type = _numeric_type(binding.norm_weight.dtype)
    a_type = _numeric_type(binding.A_log.dtype)
    bias_type = _numeric_type(binding.dt_bias.dtype)
    index_type = _numeric_type(binding.state_indices.dtype)
    vtypes = (
        BFloat16,
        weight_type,
        Int64,
        Uint8,
        Int32,
        BFloat16,
        BFloat16,
        BFloat16,
        a_type,
        bias_type,
        Float32,
        Int32,
        index_type,
        Int32,
        Int32,
        BFloat16,
        BFloat16,
        norm_type,
        Float32,
        Float32,
        Float32,
    )
    torch_types = {
        BFloat16: torch.bfloat16,
        Float32: torch.float32,
        Int32: torch.int32,
        Int64: torch.int64,
        Uint8: torch.uint8,
    }
    examples = _scalar_gdn_operands(binding, conv)
    specifications = tuple(
        (
            tuple(tensor.shape),
            torch_types[kind],
            conv.x.device,
            tuple(
                None if axis in _SCALAR_GDN_RUNTIME_STRIDES.get(name, ()) else stride
                for axis, stride in enumerate(tensor.stride())
            ),
        )
        for name, tensor, kind in zip(
            _SCALAR_GDN_OPERAND_NAMES, examples, vtypes, strict=True
        )
    )
    scalar_paged = {
        "conv_state",
        "recurrent_state",
        "delta_cache",
        "keys_cache",
        "decay_cache",
    }
    scalar_mutable = {
        "conv_state",
        "output",
        "delta_cache",
        "keys_cache",
        "decay_cache",
    }
    _check_operands(
        examples,
        specifications,
        operand_names=_SCALAR_GDN_OPERAND_NAMES,
        mutable=scalar_mutable,
        paged=scalar_paged,
    )
    if (
        binding.recurrent_state.data_ptr() % 16 != 0
        or binding.recurrent_state.stride(0) % 4 != 0
        or binding.keys_cache.data_ptr() % 16 != 0
        or binding.keys_cache.stride(0) % 4 != 0
    ):
        raise ValueError(
            "fused scalar-GDN verify requires 16-byte aligned recurrent_state and keys_cache"
        )
    if plan is not None:
        expected_weight = str(conv.conv_weight.dtype).removeprefix("torch.")
        expected_norm = str(binding.norm_weight.dtype).removeprefix("torch.")
        if (
            prepared_fused.query.conv_strides != conv_strides
            or prepared_fused.query.weight_dtype != expected_weight
            or prepared_fused.query.norm_dtype != expected_norm
            or prepared_fused.query.record_width != record_width
        ):
            raise ValueError(
                "prepared fused scalar-GDN verify plan differs from binding geometry or dtypes"
            )
    elif use_parallel:
        device_ordinal = binding.output.device.index
        if device_ordinal is None:
            device_ordinal = torch.cuda.current_device()
        use_pdl = get_sm_version(device_ordinal) >= 90
        qk_types = (
            BFloat16,
            weight_type,
            Int64,
            Uint8,
            Int32,
            BFloat16,
            Int32,
            index_type,
            Int32,
            Float32,
            Float32,
        )
        v_types = (*vtypes[:19], Float32, Float32, Float32)
        base_key = (
            "scalar_gdn_parallel",
            query.key_heads,
            query.value_heads,
            query.state_index_columns,
            record_width,
            int(eff_block_v),
            bool(use_pdl),
            query.null_state_index,
            query.gate_activation,
            bool(round_normalized),
            cq.max_speculative_tokens,
            cq.input_row_stride,
            tuple(int(s) for s in conv_strides),
            str(conv.conv_weight.dtype),
            str(binding.norm_weight.dtype),
            query.a_log_dtype,
            query.dt_bias_dtype,
            query.state_indices_dtype,
        )
        with torch.cuda.device(binding.output.device):
            qk_kernel = _ScalarGdnQkConvNormPdl(
                query,
                cq,
                tuple(int(s) for s in conv_strides),
                weight_type,
                record_width=record_width,
                use_pdl=use_pdl,
            )
            launch_qk = b12x_compile(
                qk_kernel,
                *(_fake_pointer(t) for t in qk_types),
                *(Int64(1) for _ in range(4)),
                Int32(1),
                Float32(1.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_decode.scalar_gdn_fused_verify_qk", 2, base_key
                ),
            )
            v_rows_per_thread = _parallel_scalar_gdn_rows_per_thread(int(eff_block_v))
            v_kernel = _ScalarGdnVRecurrenceNormPdl(
                query,
                cq,
                int(eff_block_v),
                tuple(int(s) for s in conv_strides),
                weight_type,
                norm_type,
                round_normalized=bool(round_normalized),
                record_width=record_width,
                use_pdl=use_pdl,
                rows_per_thread=v_rows_per_thread,
            )
            launch_v = b12x_compile(
                v_kernel,
                *(_fake_pointer(t) for t in v_types),
                *(Int64(1) for _ in range(13)),
                Int32(1),
                Int32(1),
                Float32(1e-6),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_decode.scalar_gdn_fused_verify_v",
                    4,
                    (*base_key, int(v_rows_per_thread)),
                ),
            )
        launch = _ScalarGdnParallelLaunches(
            qk=launch_qk, v=launch_v, block_v=int(eff_block_v)
        )
    else:
        key = (
            "scalar_gdn",
            query.key_heads,
            query.value_heads,
            query.state_index_columns,
            record_width,
            int(block_v),
            query.null_state_index,
            query.gate_activation,
            bool(round_normalized),
            cq.max_speculative_tokens,
            cq.input_row_stride,
            tuple(int(s) for s in conv_strides),
            str(conv.conv_weight.dtype),
            str(binding.norm_weight.dtype),
            query.a_log_dtype,
            query.dt_bias_dtype,
            query.state_indices_dtype,
        )
        with torch.cuda.device(binding.output.device):
            kernel = _ScalarGdnFusedVerify(
                query,
                cq,
                int(block_v),
                tuple(int(s) for s in conv_strides),
                weight_type,
                norm_type,
                round_normalized=bool(round_normalized),
                record_width=record_width,
            )
            launch = b12x_compile(
                kernel,
                *(_fake_pointer(t) for t in vtypes),
                *(Int64(1) for _ in range(12)),
                Int32(1),
                Int32(1),
                Float32(1.0),
                Float32(1e-6),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_decode.scalar_gdn_fused_verify", 4, key
                ),
            )

    q_norm_shape = (capacity, query.key_heads, record_width, 128)

    def _resolve_q_norm(dyn_binding, tensors):
        from ._impl import _overlaps, _paged_overlaps

        q_norm = getattr(dyn_binding, "q_norm_scratch", None)
        if q_norm is None:
            raise ValueError(
                f"fused scalar-GDN parallel verify requires caller-supplied q_norm_scratch "
                f"with shape {q_norm_shape}, float32, contiguous inner dims, and 16-byte alignment "
                "(declared via plan_kda_fused_verify().scratch_specs())"
            )
        if (
            not isinstance(q_norm, torch.Tensor)
            or q_norm.dtype != torch.float32
            or tuple(q_norm.shape) != q_norm_shape
            or q_norm.device != dyn_binding.output.device
            or q_norm.stride()[1:] != (record_width * 128, 128, 1)
            or q_norm.stride(0) < query.key_heads * record_width * 128
            or q_norm.data_ptr() % 16 != 0
            or q_norm.stride(0) % 4 != 0
        ):
            raise ValueError(
                f"fused scalar-GDN q_norm_scratch must have shape {q_norm_shape}, float32, contiguous inner dims, and 16-byte alignment"
            )
        for name, other in zip(_SCALAR_GDN_OPERAND_NAMES, tensors, strict=True):
            ov = _paged_overlaps if name in scalar_paged else _overlaps
            if ov(q_norm, other):
                raise ValueError(
                    f"fused scalar-GDN q_norm_scratch must not overlap {name}"
                )
        return q_norm

    def build_args(binding, conv):
        if getattr(conv, "conv_bias", None) is not None:
            raise ValueError(
                "fused scalar-GDN verify does not support convolution bias"
            )
        _shared_metadata(binding, conv)
        tensors = _scalar_gdn_operands(binding, conv)
        _check_operands(
            tensors,
            specifications,
            operand_names=_SCALAR_GDN_OPERAND_NAMES,
            mutable=scalar_mutable,
            paged=scalar_paged,
        )
        if (
            binding.recurrent_state.data_ptr() % 16 != 0
            or binding.recurrent_state.stride(0) % 4 != 0
            or binding.keys_cache.data_ptr() % 16 != 0
            or binding.keys_cache.stride(0) % 4 != 0
        ):
            raise ValueError(
                "fused scalar-GDN verify requires 16-byte aligned recurrent_state and keys_cache"
            )
        ptrs = tuple(_pointer(t, ty) for t, ty in zip(tensors, vtypes, strict=True))
        if isinstance(launch, _ScalarGdnParallelLaunches):
            q_norm = _resolve_q_norm(binding, tensors)
            q_norm_ptr = _pointer(q_norm, Float32)
            qk_args = (
                ptrs[0],
                ptrs[1],
                ptrs[2],
                ptrs[3],
                ptrs[4],
                ptrs[5],
                ptrs[11],
                ptrs[12],
                ptrs[13],
                q_norm_ptr,
                ptrs[19],
                conv.conv_state.stride(0),
                binding.state_indices.stride(0),
                q_norm.stride(0),
                binding.keys_cache.stride(0),
                binding.state_indices.shape[0],
            )
            v_args = (
                *ptrs[:19],
                q_norm_ptr,
                ptrs[19],
                ptrs[20],
                conv.conv_state.stride(0),
                binding.state_indices.stride(0),
                binding.recurrent_state.stride(0),
                binding.delta_cache.stride(0),
                q_norm.stride(0),
                binding.keys_cache.stride(0),
                binding.decay_cache.stride(0),
                binding.a.stride(0),
                binding.a.stride(1),
                binding.b.stride(0),
                binding.b.stride(1),
                binding.z.stride(0),
                binding.z.stride(1),
                binding.state_indices.shape[0],
                binding.output.shape[0],
            )
            return (qk_args, v_args)
        return (
            *ptrs,
            conv.conv_state.stride(0),
            binding.state_indices.stride(0),
            binding.recurrent_state.stride(0),
            binding.delta_cache.stride(0),
            binding.keys_cache.stride(0),
            binding.decay_cache.stride(0),
            binding.a.stride(0),
            binding.a.stride(1),
            binding.b.stride(0),
            binding.b.stride(1),
            binding.z.stride(0),
            binding.z.stride(1),
            binding.state_indices.shape[0],
            binding.output.shape[0],
        )

    if (
        not retain_examples
        and isinstance(launch, _ScalarGdnParallelLaunches)
        and getattr(binding, "q_norm_scratch", None) is not None
    ):
        _resolve_q_norm(binding, examples)
    args = build_args(binding, conv) if retain_examples else None
    return FusedVerifyBinding(
        binding if retain_examples else None,
        conv if retain_examples else None,
        launch,
        args,
        build_args,
        binding.output.device,
        decay_mode="scalar_gdn",
    )


def prepare(
    binding,
    conv,
    *,
    retain_examples=True,
    plan=None,
    decay_mode="kda",
    round_normalized=False,
):
    """Compile (cached by geometry) and pre-build the launch arguments of the fused verify."""
    if decay_mode == "scalar_gdn":
        return _prepare_scalar_gdn(
            binding,
            conv,
            retain_examples=retain_examples,
            plan=plan,
            round_normalized=round_normalized,
        )
    if decay_mode != "kda":
        raise ValueError(f"unsupported fused verify decay_mode: {decay_mode!r}")
    from b12x.preparation.types import require_prepared

    state = require_prepared(binding.plan, "attention.gdn")
    query = state.query
    layout = state.layout
    # Prefer 4-CTA clusters (block_v=32, 8 warps = 1 pass over window<=8) over
    # 8-CTA clusters (block_v=16, 2 waves in C4): bitwise identical, 1.31x faster in C4.
    block_v = 32 if layout.recurrent_block_v in (16, 32) else layout.recurrent_block_v
    tiles = 128 // int(block_v)
    if (
        isinstance(binding.output, torch.Tensor)
        and binding.output.device.type == "cuda"
    ):
        active_sms = get_active_sm_count(binding.output.device)
        if active_sms < tiles:
            raise ValueError(
                f"fused KDA verify requires active SM count ({active_sms}) >= cluster size ({tiles})"
            )
    cq = require_prepared(conv.plan, "sequence.short_conv").query
    if not query.recover_speculative_state:
        raise ValueError("fused KDA verify requires recover_speculative_state")
    if (
        not _query_is_kda(query)
        or block_v not in (16, 32)
        or query.value_heads != query.key_heads
    ):
        raise ValueError(
            "fused KDA verify requires recurrent_block_v 16 or 32 and KDA heads"
        )
    if (
        cq.mode != "decode"
        or cq.max_speculative_tokens < 1
        or cq.kernel_size != 4
        or cq.dilation != 1
    ):
        raise ValueError(
            "fused KDA verify requires speculative decode convolution, kernel 4, dilation 1"
        )
    if (
        cq.channels != 3 * query.value_heads * 128
        or not cq.round_before_silu
        or conv.conv_bias is not None
    ):
        raise ValueError(
            "fused KDA verify requires 3 x heads x 128 channels, BF16 rounding, no bias"
        )
    if query.state_index_columns > 8:
        raise ValueError(
            "fused KDA verify requires a verify window of at most 8 tokens"
        )
    if cq.max_speculative_tokens + 1 < query.state_index_columns:
        raise ValueError(
            "fused KDA verify requires a conv window covering the verify window"
        )
    _shared_metadata(binding, conv)
    from ._preparation import _kda_strides

    strides = _kda_strides(
        binding.mixed_qkv,
        binding.raw_g,
        binding.raw_beta,
        binding.dt_bias,
        binding.recurrent_state,
        binding.output,
    )
    if any(
        strides[index] != query.kda_strides[index]
        for index in (0, 1, 2, 5, 7, 8, 9, 10)
    ):
        raise ValueError(
            "fused KDA preparation strides differ from the selected recurrence plan"
        )
    if conv.x.stride() != (cq.input_row_stride, 1):
        raise ValueError(
            "fused KDA preparation input strides differ from the convolution plan"
        )
    for name, dtype in (
        ("A_log", query.a_log_dtype),
        ("dt_bias", query.dt_bias_dtype),
        ("state_indices", query.state_indices_dtype),
    ):
        if getattr(binding, name).dtype != getattr(torch, dtype):
            raise ValueError(
                f"fused KDA {name} dtype differs from the selected recurrence plan"
            )
    if binding.mixed_qkv.data_ptr() != conv.out.data_ptr():
        raise ValueError(
            "fused KDA verify requires the conv output to be the recurrence input"
        )
    if (
        conv.x.stride(1) != 1
        or binding.z.stride(2) != 1
        or binding.output.stride(2) != 1
    ):
        raise ValueError("fused KDA verify requires unit inner strides")
    if conv.conv_weight.stride() != (
        cq.kernel_size,
        1,
    ) or binding.norm_weight.stride() != (1,):
        raise ValueError("fused KDA verify requires contiguous conv and norm weights")
    capacity = binding.state_indices.shape[0]
    if (
        cq.max_seqs != capacity
        or binding.num_accepted_tokens.data_ptr() != conv.num_accepted_tokens.data_ptr()
    ):
        raise ValueError(
            "fused KDA verify requires one request capacity and shared accepted counts"
        )
    conv_strides = (conv.conv_state.stride(1), conv.conv_state.stride(2))
    weight_type = _numeric_type(conv.conv_weight.dtype)
    norm_type = _numeric_type(binding.norm_weight.dtype)
    a_type = _numeric_type(binding.A_log.dtype)
    bias_type = _numeric_type(binding.dt_bias.dtype)
    index_type = _numeric_type(binding.state_indices.dtype)
    vtypes = (
        BFloat16,
        weight_type,
        Int64,
        Uint8,
        Int32,
        BFloat16,
        BFloat16,
        BFloat16,
        a_type,
        bias_type,
        Float32,
        Int32,
        index_type,
        Int32,
        Int32,
        BFloat16,
        BFloat16,
        norm_type,
        Float32,
        BFloat16,
    )
    strides = (*query.kda_strides[:6], 0, *query.kda_strides[7:])
    key = (
        query.value_heads,
        query.state_index_columns,
        block_v,
        query.null_state_index,
        cq.max_speculative_tokens,
        cq.input_row_stride,
        conv_strides,
        str(conv.conv_weight.dtype),
        str(binding.norm_weight.dtype),
        query.a_log_dtype,
        query.dt_bias_dtype,
        query.state_indices_dtype,
        strides,
    )
    torch_types = {
        BFloat16: torch.bfloat16,
        Float32: torch.float32,
        Int32: torch.int32,
        Int64: torch.int64,
        Uint8: torch.uint8,
    }
    examples = _operands(binding, conv)
    specifications = tuple(
        (
            tuple(tensor.shape),
            torch_types[kind],
            conv.x.device,
            tuple(
                None if axis in _RUNTIME_STRIDES.get(name, ()) else stride
                for axis, stride in enumerate(tensor.stride())
            ),
        )
        for name, tensor, kind in zip(_OPERAND_NAMES, examples, vtypes, strict=True)
    )
    _check_operands(examples, specifications)
    # Retain immutable metadata only; plans can own the example tensors.
    recurrence_semantics = tuple(
        (name, getattr(query, name)) for name in _RECURRENCE_SEMANTICS
    )
    convolution_semantics = tuple(
        (name, getattr(cq, name)) for name in _CONVOLUTION_SEMANTICS
    )

    if plan is not None:
        prepared_fused = require_prepared(
            plan, "sequence.kda_fused_verify", binding.output.device
        )
        expected_weight = str(conv.conv_weight.dtype).removeprefix("torch.")
        expected_norm = str(binding.norm_weight.dtype).removeprefix("torch.")
        if (
            prepared_fused.query.block_v != block_v
            or prepared_fused.query.conv_strides != conv_strides
            or prepared_fused.query.weight_dtype != expected_weight
            or prepared_fused.query.norm_dtype != expected_norm
        ):
            raise ValueError(
                "prepared fused KDA verify plan differs from binding geometry or dtypes"
            )
        launch = prepared_fused.launch
    else:
        with torch.cuda.device(binding.output.device):
            kernel = _FusedVerify(
                query, cq, block_v, conv_strides, weight_type, norm_type
            )
            launch = b12x_compile(
                kernel,
                *(_fake_pointer(t) for t in vtypes),
                *(Int64(1) for _ in range(9)),
                Int32(1),
                Int32(1),
                Float32(1.0),
                Float32(-5.0),
                Float32(1e-6),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_decode.kda_fused_verify", 4, key
                ),
            )

    def build_args(binding, conv):
        if getattr(conv, "conv_bias", None) is not None:
            raise ValueError("fused KDA verify does not support convolution bias")
        _check_dynamic_plan(binding, "attention.gdn", recurrence_semantics)
        _check_dynamic_plan(conv, "sequence.short_conv", convolution_semantics)
        _shared_metadata(binding, conv)
        tensors = _operands(binding, conv)
        _check_operands(tensors, specifications)
        return (
            *(_pointer(t, ty) for t, ty in zip(tensors, vtypes, strict=True)),
            conv.conv_state.stride(0),
            binding.state_indices.stride(0),
            binding.recurrent_state.stride(0),
            binding.correction_cache.stride(0),
            binding.kg_cache.stride(0),
            binding.raw_beta.stride(0),
            binding.raw_beta.stride(1),
            binding.z.stride(0),
            binding.z.stride(1),
            binding.state_indices.shape[0],
            binding.output.shape[0],
        )

    args = build_args(binding, conv) if retain_examples else None
    return FusedVerifyBinding(
        binding if retain_examples else None,
        conv if retain_examples else None,
        launch,
        args,
        build_args,
        binding.output.device,
    )


def prepare_kda_fused_verify(
    binding,
    conv,
    *,
    retain_examples=True,
    plan=None,
    decay_mode="kda",
    round_normalized=False,
):
    """Prepare experimental fused KDA or scalar-GDN recovery verification and short convolution.

    Calling this experimental API explicitly opts in; no environment switch is
    required. Prepare before capture. The supported contract is kernel size 4,
    dilation 1, no convolution bias, BF16 rounding, equal KDA heads (or
    divisible key/value heads for ``decay_mode='scalar_gdn'``),
    recurrent block size 16 or 32, and at most eight verification positions.
    Convolution and recurrence must share starts, accepted counts, live counts,
    and (for KDA) the convolution-output/recurrence-input allocation. That
    intermediate output is not written by the fused kernel.

    When ``plan`` (from ``plan_kda_fused_verify``) is prepared through
    ``PreparationSession``, this function reuses its compiled launcher without
    compiling outside the session. For parallel ``decay_mode='scalar_gdn'``
    execution, callers must supply ``binding.q_norm_scratch`` matching the
    ``q_norm_scratch`` buffer declared by
    ``plan_kda_fused_verify(...).scratch_specs()``.

    With ``retain_examples=False`` the binding keeps only compiled programs and
    tensor metadata. Supply ``binding`` and ``conv`` to ``run_kda_fused_verify``
    for each invocation; shapes, dtypes, devices and compiled strides must match.
    """
    return prepare(
        binding,
        conv,
        retain_examples=retain_examples,
        plan=plan,
        decay_mode=decay_mode,
        round_normalized=round_normalized,
    )


def run_kda_fused_verify(
    fused, *, binding=None, conv=None, lower_bound=-5.0, eps=1e-6, scale=None
):
    """Run the explicitly selected experimental fused KDA or scalar-GDN operation during capture.

    The preparation limits documented by ``prepare_kda_fused_verify`` apply.
    Omit both operands to use retained examples, or supply both for a dynamic
    invocation, including when preparation used ``retain_examples=False``.
    Dynamic calls preserve prepared shapes and compiled strides; launch-time
    outer strides may vary. Kernel semantics, including the null-state policy,
    remain fixed by preparation. Planless tensor operands inherit those semantics;
    any attached plans must agree with them without changing prepared capacities.
    Convolution bias remains unsupported. Mutable operands must not overlap each other or
    read-only operands. Scalars must be finite with scale/epsilon positive and
    (for KDA) the gate lower bound negative. Returns the supplied or retained output.
    """
    scale, lower_bound, eps = _scalars(
        scale, lower_bound, eps, decay_mode=getattr(fused, "decay_mode", "kda")
    )
    if (binding is None) != (conv is None):
        raise ValueError("fused KDA dynamic invocation requires both binding and conv")
    if binding is None:
        fused.run(scale=scale, lower_bound=lower_bound, eps=eps)
        return fused.binding.output
    fused.run_dynamic(binding, conv, scale=scale, lower_bound=lower_bound, eps=eps)
    return binding.output
