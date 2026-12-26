"""Capture-safe direct-route compact W4A8 materialized micro path."""

from __future__ import annotations

from b12x._lib.program_cache import program_cache
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8_compact_projection import (
    W4A8CompactCoalesceRoutesKernel,
    W4A8CompactCoalescedFC1Kernel,
    W4A8CompactCoalescedFC2Kernel,
    W4A8CompactMicroProjectionActivationKernel,
    W4A8CompactMicroProjectionKernel,
    W4A8CompactTopkSumKernel,
    compact_fc1_min_blocks_per_mp,
)
from b12x.moe._shared.kernels.w4a8_compact_activation import (
    W4A8CompactMicroActivationKernel,
)
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    normalize_w4a8_weight_pack,
    require_compiled_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)


_ALIGN = 256
_COALESCED_MAX_TOKENS = 170
_COALESCED_MAX_PAIRS = 1024
_SPLIT_K_MAX_SLOTS_128 = 448
_SPLIT_K_MAX_BASE_TASKS = 448


def _ceil_div(x: int, y: int) -> int:
    return (int(x) + int(y) - 1) // int(y)


def _align_up(x: int, alignment: int = _ALIGN) -> int:
    return _ceil_div(x, alignment) * alignment


def _coalesced_eligible(
    max_tokens: int,
    num_topk: int,
    fc1_tile_n: int = 128,
    *,
    k: int | None = None,
    fc1_split_k: bool = True,
    sm_count: int | None = None,
) -> bool:
    cap = int(max_tokens)
    if (
        int(fc1_tile_n) not in (64, 128)
        or cap < 1
        or cap > _COALESCED_MAX_TOKENS
        or cap * int(num_topk) > _COALESCED_MAX_PAIRS
    ):
        return False
    if cap == 1:
        # Untuned default heuristic: skip M=1 coalescing on sm_count < 64 so
        # the default launches single-wave tile_n=64 CTAs without split-K
        # overhead; autotuning or an explicit coalesced=True override can still
        # select the coalesced path.
        if not bool(fc1_split_k):
            return False
        if sm_count is not None and int(sm_count) < 64:
            return False
        if k is not None:
            k128 = int(k) // 128
            if not any(k128 % s == 0 and k128 >= 4 * s for s in (10, 8, 5, 4, 2)):
                return False
    return True


def compact_micro_fc1_min_blocks(
    max_tokens: int,
    num_topk: int,
    fc1_tile_n: int,
    fc1_pipeline_stages: int,
    *,
    k: int | None = None,
    fc1_split_k: bool = True,
    sm_count: int | None = None,
    coalesced: bool | None = None,
) -> int:
    """Return FC1 min_blocks_per_mp for the resolved compact micro kernel."""
    resolved_coalesced = (
        _coalesced_eligible(
            max_tokens,
            num_topk,
            fc1_tile_n,
            k=k,
            fc1_split_k=fc1_split_k,
            sm_count=sm_count,
        )
        if coalesced is None
        else bool(coalesced)
    )
    return compact_fc1_min_blocks_per_mp(
        coalesced=resolved_coalesced, tile_n=fc1_tile_n, stages=fc1_pipeline_stages
    )


def _split_k_buffer_sizes(
    max_tokens: int, num_topk: int, n: int
) -> tuple[int, int, int]:
    """Return (max_group_rows, partials_bytes, max_base_tasks) for FC1 split-K."""
    cap = int(max_tokens)
    rows = cap * int(num_topk)
    if cap > _COALESCED_MAX_TOKENS or rows > _COALESCED_MAX_PAIRS:
        return 1, 4, 0
    max_group_rows = min(rows, 8)
    n_tiles_128 = _ceil_div(n, 128)
    max_slots_128 = min(_SPLIT_K_MAX_SLOTS_128, rows * n_tiles_128 * 10)
    partials_bytes = max_slots_128 * max_group_rows * 2 * 128 * 4
    max_base_tasks = min(_SPLIT_K_MAX_BASE_TASKS, rows * _ceil_div(n, 64))
    return max_group_rows, partials_bytes, max_base_tasks


@program_cache
def _layout(
    max_tokens: int, num_topk: int, k: int, n: int
) -> dict[str, tuple[int, int]]:
    """Return aligned byte ranges for the caller-owned micro workspace."""
    cap = int(max_tokens)
    topk = int(num_topk)
    if cap < 1 or topk < 1 or k < 1 or n < 1:
        raise ValueError("max_tokens, num_topk, k, and n must be positive")
    if k % 128 or n < 64 or n % 64:
        raise ValueError(
            "compact W4A8 micro requires K divisible by 128 and N divisible by 64"
        )
    rows = cap * topk
    n_tiles = _ceil_div(n, 128)
    n_padded = n_tiles * 128
    coalesce_meta_bytes = (
        (1 + 10 * rows) * 4
        if cap <= _COALESCED_MAX_TOKENS and rows <= _COALESCED_MAX_PAIRS
        else 4
    )
    route_outputs_bytes = (
        rows * k * 2
        if cap <= _COALESCED_MAX_TOKENS and rows <= _COALESCED_MAX_PAIRS
        else 4
    )
    _, split_k_partials_bytes, max_split_base_tasks = _split_k_buffer_sizes(
        cap, topk, n
    )
    split_k_arrive_bytes = max(1, max_split_base_tasks) * 4
    regions = (
        ("a_values", cap * k),
        ("a_scales", cap * (k // 32)),
        ("a_mma_scales", _ceil_div(cap, 128) * _ceil_div(k, 128) * 512),
        ("projections", cap * topk * 2 * n * 2),
        ("intermediate", rows * n_padded + rows * n_tiles * 4),
        ("coalesce_meta", coalesce_meta_bytes),
        ("route_outputs", route_outputs_bytes),
        ("split_k_partials", split_k_partials_bytes),
        ("split_k_arrive", split_k_arrive_bytes),
    )
    offset = 0
    result: dict[str, tuple[int, int]] = {}
    for name, size in regions:
        offset = _align_up(offset)
        result[name] = (offset, int(size))
        offset += int(size)
    result["total"] = (0, _align_up(offset))
    return result


def micro_scratch_nbytes(max_tokens: int, k: int, n: int, num_topk: int) -> int:
    """Exact 256-byte-aligned workspace requirement for the compact micro path."""
    return _layout(max_tokens, num_topk, k, n)["total"][1]


def _ptr(dtype: object, tensor: torch.Tensor, *, align: int = 16):
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
    )


class _DirectW4A8CompactLaunch:
    def __init__(
        self,
        *,
        max_tokens: int,
        num_topk: int,
        k: int,
        n: int,
        experts: int,
        input_scale_count: int,
        down_scale_count: int,
        swiglu_limit: float | None,
        fast_math: bool,
        fc1_tile_n: int = 128,
        csf_inline_scales: bool = False,
        fc1_max_copy_groups: int = 2,
        fuse_input_quantization: bool = False,
        fc1_pipeline_stages: int = 2,
        coalesced: bool | None = None,
        use_pdl: bool = False,
        fc1_split_k: bool = True,
        sm_count: int | None = None,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    ):
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        if sm_count is None:
            if not torch.cuda.is_available():
                raise ValueError(
                    "W4A8CompactMicroKernel requires explicit sm_count when no CUDA device is available"
                )
            resolved_sm_count = int(get_active_sm_count(torch.cuda.current_device()))
        else:
            resolved_sm_count = int(sm_count)
        if resolved_sm_count <= 0:
            raise ValueError(f"sm_count must be positive, got {resolved_sm_count}")
        self.capacity = max_tokens
        self.topk = num_topk
        self.k = k
        self.n = n
        self.experts = experts
        self.input_scale_count = input_scale_count
        self.down_scale_count = down_scale_count
        self.activation = W4A8CompactMicroActivationKernel(
            n,
            experts,
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
        )
        if coalesced is None:
            self.coalesced = _coalesced_eligible(
                max_tokens,
                num_topk,
                fc1_tile_n,
                k=k,
                fc1_split_k=fc1_split_k,
                sm_count=resolved_sm_count,
            )
        else:
            self.coalesced = bool(coalesced)
            if self.coalesced and (
                fc1_tile_n not in (64, 128)
                or max_tokens > _COALESCED_MAX_TOKENS
                or max_tokens * num_topk > _COALESCED_MAX_PAIRS
            ):
                raise ValueError(
                    "coalesced compact W4A8 requires fc1_tile_n in (64, 128), "
                    f"max_tokens <= {_COALESCED_MAX_TOKENS}, and "
                    f"max_tokens * num_topk <= {_COALESCED_MAX_PAIRS}"
                )
        self.fuse_activation = self.coalesced or (
            fc1_tile_n == 128 and 4 <= self.capacity <= 8
        )
        if fuse_input_quantization and not self.fuse_activation:
            raise ValueError(
                "fused input quantization requires paired compact projections"
            )
        self.fuse_input_quantization = bool(fuse_input_quantization)
        # Consumer PDL is wired for the coalesced four-kernel decode chain
        # (coalesce -> FC1 -> FC2 -> topk_sum). The non-coalesced path dispatches
        # materialized phase-2 kernels that keep standard launch ordering.
        self.use_pdl = bool(use_pdl) and self.coalesced
        self.fc1_split_k = bool(fc1_split_k) and self.coalesced
        self.sm_count = resolved_sm_count
        max_group_rows, partials_bytes, max_base_tasks = _split_k_buffer_sizes(
            self.capacity, self.topk, self.n
        )
        self.split_k_partials_floats = max(1, partials_bytes // 4)
        self.split_k_arrive_len = max(1, max_base_tasks)
        if self.coalesced:
            max_pairs = self.capacity * self.topk
            if self.fc1_split_k:
                slot_bytes = max_group_rows * 2 * fc1_tile_n * 4
                max_split_slots = partials_bytes // slot_bytes
                fc1_min_blocks = compact_fc1_min_blocks_per_mp(
                    coalesced=True, tile_n=fc1_tile_n, stages=fc1_pipeline_stages
                )
                split_k_target_tasks = self.sm_count * fc1_min_blocks
                split_k_wave_tail = self.sm_count <= 64
                if split_k_wave_tail:
                    # On small-SM GPUs (sm_count <= 64), allow wave-tail split_k=2
                    # across all tasks that fit in the preallocated split-K scratch.
                    split_k_max_base_tasks = min(
                        max_base_tasks, max(1, max_split_slots // 2)
                    )
                else:
                    # Cap base tasks at split_k_target_tasks // 4 to stay in the
                    # winning sk >= 4 regime and avoid sk = 2 drag on SM120.
                    split_k_max_base_tasks = max(1, split_k_target_tasks // 4)
                max_split_base_tasks = min(max_base_tasks, split_k_max_base_tasks)
            else:
                max_split_slots = 0
                max_split_base_tasks = 0
                split_k_target_tasks = 0
                split_k_max_base_tasks = 0
                split_k_wave_tail = False
            self.projection = W4A8CompactCoalescedFC1Kernel(
                k,
                n,
                num_topk,
                max_pairs,
                self.activation,
                tile_n=fc1_tile_n,
                csf_inline=csf_inline_scales,
                max_copy_groups=fc1_max_copy_groups,
                fuse_input_quantization=self.fuse_input_quantization,
                pipeline_stages=fc1_pipeline_stages,
                use_pdl=self.use_pdl,
                max_group_rows=max_group_rows,
                max_split_slots=max_split_slots,
                max_split_base_tasks=max_split_base_tasks,
                split_k_target_tasks=split_k_target_tasks,
                split_k_max_base_tasks=split_k_max_base_tasks,
                weight_pack=self.weight_pack,
                split_k_wave_tail=split_k_wave_tail,
                sm_count=self.sm_count,
            )
            self.coalesce = W4A8CompactCoalesceRoutesKernel(
                max_pairs,
                experts,
                use_pdl=self.use_pdl,
                max_split_base_tasks=(
                    self.projection.split_k_max_base_tasks
                    if self.projection.split_k_enabled
                    else 0
                ),
            )
            self.phase2 = W4A8CompactCoalescedFC2Kernel(
                k,
                n,
                max_pairs,
                csf_inline=csf_inline_scales,
                use_pdl=self.use_pdl,
                weight_pack=self.weight_pack,
            )
            self.topk_sum = W4A8CompactTopkSumKernel(
                k, num_topk, experts, use_pdl=self.use_pdl
            )
        elif self.fuse_activation:
            self.projection = W4A8CompactMicroProjectionActivationKernel(
                k,
                n,
                num_topk,
                self.activation,
                csf_inline=csf_inline_scales,
                max_copy_groups=fc1_max_copy_groups,
                fuse_input_quantization=self.fuse_input_quantization,
                pipeline_stages=fc1_pipeline_stages,
                weight_pack=self.weight_pack,
            )
            self.phase2 = W4A8MaterializedPhase2Kernel(
                source_tile_m=1,
                deterministic_output=True,
                direct_routes=True,
                fused_topk=num_topk,
                n64_repacked=self.n % 128 == 64,
                n64_tail=self.n % 128 == 64,
                weight_pack=self.weight_pack,
            )
        else:
            self.projection = W4A8CompactMicroProjectionKernel(
                k,
                n,
                num_topk,
                tile_n=fc1_tile_n,
                csf_inline=csf_inline_scales,
                max_copy_groups=fc1_max_copy_groups,
                pipeline_stages=fc1_pipeline_stages,
                weight_pack=self.weight_pack,
            )
            self.phase2 = W4A8MaterializedPhase2Kernel(
                source_tile_m=1,
                deterministic_output=True,
                direct_routes=True,
                fused_topk=num_topk,
                n64_repacked=self.n % 128 == 64,
                n64_tail=self.n % 128 == 64,
                weight_pack=self.weight_pack,
            )

        if not self.coalesced and self.capacity == 16:
            self.phase2._route_buffer_slots = (
                (self.topk + self.phase2.fused_groups - 1)
                // self.phase2.fused_groups
                * self.phase2.fused_groups
            )

        if csf_inline_scales:
            from b12x._lib.quant.csf_inline import CsfInlineReader

            # Weight CSF scale planes (w13_sfb, w2_sfb) are immutable across the
            # PDL chain, so non-coherent read-only cache loads (ld.global.nc)
            # are safe while dynamic upstream tensors retain coherent PDL reads.
            self.projection.csf_reader = CsfInlineReader(
                (2 * n, k // 32, 1, 9, n, k // 32, experts, 8, 1, 3, 2),
                coherent=False,
            )
            self.phase2.csf_inline = True
            self.phase2.csf_reader = CsfInlineReader(
                (k, n // 32, 1, 9, k, n // 32, experts, 8, 1, 3, 1),
                coherent=False,
            )

    @cute.jit
    def __call__(
        self,
        packed_a_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        source_a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        w13_scales_ptr: cute.Pointer,
        intermediate_ptr: cute.Pointer,
        projections_ptr: cute.Pointer,
        coalesce_meta_ptr: cute.Pointer,
        route_outputs_ptr: cute.Pointer,
        split_k_partials_ptr: cute.Pointer,
        split_k_arrive_ptr: cute.Pointer,
        token_weights_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        input_scale_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        down_scale_ptr: cute.Pointer,
        num_pairs: Int32,
        max_active_clusters: Int32,
        stream: cuda.CUstream,
    ):
        pairs = self.capacity * self.topk
        rows = pairs
        packed_a = cute.make_tensor(
            packed_a_ptr, cute.make_layout((self.capacity * self.k,))
        )
        a_scales = cute.make_tensor(
            a_scales_ptr, cute.make_layout((self.capacity * self.k // 32,))
        )
        n_tiles = (self.n + 127) // 128
        n_padded = n_tiles * 128
        w13 = cute.make_tensor(
            w13_ptr,
            cute.make_layout((self.experts * self.n * self.k // 4,)),
        )
        w13_scales = cute.make_tensor(
            w13_scales_ptr,
            cute.make_layout((self.experts * self.n * self.k // 64,)),
        )
        w2 = cute.make_tensor(
            w2_ptr,
            cute.make_layout((self.experts * self.k * self.n // 8,)),
        )
        w2_scales = cute.make_tensor(
            w2_scales_ptr,
            cute.make_layout((self.experts * self.k * self.n // 128,)),
        )
        intermediate = cute.make_tensor(
            intermediate_ptr,
            cute.make_layout((rows * (n_padded + n_tiles * 4) // 4,)),
        )
        projections = cute.make_tensor(
            projections_ptr,
            cute.make_ordered_layout((pairs, 2 * self.n), order=(1, 0)),
        )
        token_weights = cute.make_tensor(token_weights_ptr, cute.make_layout((pairs,)))
        topk_ids = cute.make_tensor(topk_ids_ptr, cute.make_layout((pairs,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((self.experts,)))
        input_scale = cute.make_tensor(
            input_scale_ptr, cute.make_layout((self.input_scale_count,))
        )
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((self.experts,)))
        down_scale = cute.make_tensor(
            down_scale_ptr, cute.make_layout((self.down_scale_count,))
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_ordered_layout((self.capacity, self.k), order=(1, 0)),
        )
        if cutlass.const_expr(self.coalesced):
            coalesce_meta = cute.make_tensor(
                coalesce_meta_ptr, cute.make_layout((1 + 10 * pairs,))
            )
            route_outputs = cute.make_tensor(
                route_outputs_ptr, cute.make_layout((pairs * self.k,))
            )
            split_k_partials = cute.make_tensor(
                split_k_partials_ptr, cute.make_layout((self.split_k_partials_floats,))
            )
            split_k_arrive = cute.make_tensor(
                split_k_arrive_ptr, cute.make_layout((self.split_k_arrive_len,))
            )
            self.coalesce(
                topk_ids,
                coalesce_meta,
                num_pairs,
                stream,
                split_k_arrive=split_k_arrive,
            )
            source_a = cute.make_tensor(
                source_a_ptr, cute.make_layout((self.capacity * self.k,))
            )
            input_source = source_a
            if cutlass.const_expr(not self.fuse_input_quantization):
                input_source = packed_a
            self.projection(
                input_source,
                a_scales,
                w13,
                w13_scales,
                intermediate,
                coalesce_meta,
                alpha1,
                input_scale,
                num_pairs,
                max_active_clusters,
                stream,
                split_k_partials=split_k_partials,
                split_k_arrive=split_k_arrive,
            )
            self.phase2(
                intermediate,
                w2,
                w2_scales,
                route_outputs,
                token_weights,
                coalesce_meta,
                alpha2,
                down_scale,
                num_pairs,
                max_active_clusters,
                stream,
            )
            self.topk_sum(route_outputs, topk_ids, output, num_pairs, stream)
            return
        # Direct kernels only use this tensor's bounded shape, never its data.
        token_map = cute.make_tensor(intermediate_ptr, cute.make_layout((rows,)))
        unused_metadata = cute.make_tensor(intermediate_ptr, cute.make_layout((1,)))
        if cutlass.const_expr(self.fuse_activation):
            source_a = cute.make_tensor(
                source_a_ptr, cute.make_layout((self.capacity * self.k,))
            )
            input_source = source_a
            if cutlass.const_expr(not self.fuse_input_quantization):
                input_source = packed_a
            self.projection(
                input_source,
                a_scales,
                w13,
                w13_scales,
                projections,
                intermediate,
                topk_ids,
                alpha1,
                input_scale,
                num_pairs,
                max_active_clusters,
                stream,
            )
        else:
            self.projection(
                packed_a,
                a_scales,
                w13,
                w13_scales,
                projections,
                topk_ids,
                alpha1,
                input_scale,
                num_pairs,
                max_active_clusters,
                stream,
            )
            self.activation(
                projections,
                intermediate,
                topk_ids,
                num_pairs,
                stream,
            )
        self.phase2(
            intermediate,
            w2,
            w2_scales,
            output,
            token_map,
            token_weights,
            topk_ids,
            unused_metadata,
            unused_metadata,
            alpha2,
            down_scale,
            packed_a,
            Int32(n_tiles),
            Int32(self.k // 256),
            max_active_clusters,
            num_pairs,
            stream,
        )


@program_cache
def _compiled_direct_w4a8_compact_cached(
    device_index: int,
    max_tokens: int,
    num_topk: int,
    k: int,
    n: int,
    experts: int,
    ids_dtype: torch.dtype,
    input_scale_count: int,
    down_scale_count: int,
    swiglu_limit: float | None,
    fast_math: bool,
    fc1_tile_n: int,
    csf_inline_scales: bool,
    fc1_max_copy_groups: int,
    fuse_input_quantization: bool,
    fc1_pipeline_stages: int,
    coalesced: bool | None,
    use_pdl: bool,
    fc1_split_k: bool,
    sm_count: int,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
):
    use_pdl = bool(use_pdl)
    fc1_split_k = bool(fc1_split_k)
    sm_count = max(1, int(sm_count))
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    launch = _DirectW4A8CompactLaunch(
        max_tokens=max_tokens,
        num_topk=num_topk,
        k=k,
        n=n,
        experts=experts,
        input_scale_count=input_scale_count,
        down_scale_count=down_scale_count,
        swiglu_limit=swiglu_limit,
        fast_math=fast_math,
        fc1_tile_n=fc1_tile_n,
        csf_inline_scales=csf_inline_scales,
        fc1_max_copy_groups=fc1_max_copy_groups,
        fuse_input_quantization=fuse_input_quantization,
        fc1_pipeline_stages=fc1_pipeline_stages,
        coalesced=coalesced,
        use_pdl=use_pdl,
        fc1_split_k=fc1_split_k,
        sm_count=sm_count,
        weight_pack=resolved_pack,
    )
    ids_type = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64

    def dummy(dtype, align=16):
        return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)

    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=(
            device_index,
            max_tokens,
            num_topk,
            k,
            n,
            experts,
            ids_dtype,
            input_scale_count,
            down_scale_count,
            swiglu_limit,
            fast_math,
            fc1_tile_n,
            bool(csf_inline_scales),
            fc1_max_copy_groups,
            bool(fuse_input_quantization),
            fc1_pipeline_stages,
            bool(launch.coalesced),
            use_pdl,
            bool(launch.fc1_split_k),
            sm_count,
            resolved_pack,
        ),
    )
    compiled = b12x_compile(
        launch,
        dummy(cutlass.Uint8),
        dummy(cutlass.Uint8),
        dummy(cutlass.BFloat16, 2),
        dummy(cutlass.Uint32),
        dummy(cutlass.Uint32),
        dummy(cutlass.Uint32),
        dummy(cutlass.BFloat16),
        dummy(cutlass.Int32, 4),
        dummy(cutlass.BFloat16),
        dummy(cutlass.Float32),
        dummy(cutlass.Int32, 4),
        dummy(cutlass.Float32, 4),
        dummy(ids_type, 4 if ids_dtype == torch.int32 else 8),
        dummy(cutlass.Float32),
        dummy(cutlass.Float32),
        dummy(cutlass.Uint32),
        dummy(cutlass.Uint32),
        dummy(cutlass.BFloat16),
        dummy(cutlass.Float32),
        dummy(cutlass.Float32),
        Int32(1),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a8.compact_micro",
            53,
            (
                max_tokens,
                num_topk,
                k,
                n,
                experts,
                str(ids_dtype),
                input_scale_count,
                down_scale_count,
                swiglu_limit,
                fast_math,
                fc1_tile_n,
                bool(csf_inline_scales),
                fc1_max_copy_groups,
                bool(fuse_input_quantization),
                fc1_pipeline_stages,
                bool(launch.coalesced),
                bool(launch.use_pdl),
                bool(launch.fc1_split_k),
                sm_count,
                resolved_pack,
            ),
        ),
    )
    tag_compiled_w4a8_weight_pack(compiled, resolved_pack)
    return compiled


def _compiled_direct_w4a8_compact(
    device_index: int,
    max_tokens: int,
    num_topk: int,
    k: int,
    n: int,
    experts: int,
    ids_dtype: torch.dtype,
    input_scale_count: int,
    down_scale_count: int,
    swiglu_limit: float | None,
    fast_math: bool,
    fc1_tile_n: int = 128,
    csf_inline_scales: bool = False,
    fc1_max_copy_groups: int = 2,
    fuse_input_quantization: bool = False,
    fc1_pipeline_stages: int = 2,
    coalesced: bool | None = None,
    use_pdl: bool | None = None,
    fc1_split_k: bool = True,
    sm_count: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
):
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    resolved_pdl = (
        sm120_consumer_pdl_enabled(
            device_index,
            env_var="B12X_W4A8_COMPACT_PDL",
            default=(get_sm_version(device_index) >= 120),
        )
        if use_pdl is None
        else bool(use_pdl)
    )
    resolved_sms = (
        get_active_sm_count(device_index) if sm_count is None else int(sm_count)
    )
    resolved_coalesced = (
        _coalesced_eligible(
            max_tokens,
            num_topk,
            fc1_tile_n,
            k=k,
            fc1_split_k=bool(fc1_split_k),
            sm_count=resolved_sms,
        )
        if coalesced is None
        else bool(coalesced)
    )
    return _compiled_direct_w4a8_compact_cached(
        device_index,
        max_tokens,
        num_topk,
        k,
        n,
        experts,
        ids_dtype,
        input_scale_count,
        down_scale_count,
        swiglu_limit,
        fast_math,
        fc1_tile_n,
        csf_inline_scales,
        fc1_max_copy_groups,
        fuse_input_quantization,
        fc1_pipeline_stages,
        resolved_coalesced,
        resolved_pdl,
        bool(fc1_split_k),
        resolved_sms,
        resolved_pack,
    )


_compiled_direct_w4a8_compact.cache_clear = (
    _compiled_direct_w4a8_compact_cached.cache_clear
)
_compiled_direct_w4a8_compact.cache_info = (
    _compiled_direct_w4a8_compact_cached.cache_info
)


def _as_bytes(scratch: torch.Tensor) -> torch.Tensor:
    if scratch.device.type != "cuda" or not scratch.is_contiguous():
        raise ValueError("scratch must be a contiguous CUDA tensor")
    if scratch.dtype not in (torch.uint8, torch.float32):
        raise TypeError("scratch must be torch.uint8 or torch.float32")
    return scratch.view(torch.uint8).reshape(-1)


def launch_w4a8_compact_micro(
    *,
    scratch: torch.Tensor,
    output: torch.Tensor,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    input_scale: torch.Tensor,
    down_scale: torch.Tensor,
    max_tokens: int,
    num_topk: int,
    swiglu_limit: float | None,
    fast_math: bool,
    csf_inline_scales: bool = False,
    fc1_max_copy_groups: int = 2,
    fuse_input_quantization: bool = False,
    fc1_pipeline_stages: int = 2,
    _prepared_kernel=None,
    _prepared_quantize=None,
    max_active_clusters: int | None = None,
    fc1_tile_n: int = 128,
    prequant_a_values: torch.Tensor | None = None,
    prequant_a_scales: torch.Tensor | None = None,
    coalesced: bool | None = None,
    use_pdl: bool | None = None,
    fc1_split_k: bool = True,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> torch.Tensor:
    """Run compact W4A8 projections and ordered route reduction into output."""
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    if _prepared_kernel is not None:
        require_compiled_w4a8_weight_pack(
            _prepared_kernel,
            resolved_pack,
            context="launch_w4a8_compact_micro",
        )
    if max_active_clusters is not None and max_active_clusters <= 0:
        raise ValueError("max_active_clusters must be positive when set")
    has_prequant = (
        not fuse_input_quantization
        and prequant_a_values is not None
        and prequant_a_scales is not None
    )
    if (
        (
            a.dtype != torch.bfloat16
            and not (has_prequant and a.dtype == torch.float8_e4m3fn)
        )
        or a.ndim != 2
        or not a.is_contiguous()
    ):
        raise ValueError("a must be a contiguous BF16 [tokens, K] CUDA tensor")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be int32 or int64")
    if topk_weights.dtype != torch.float32:
        raise TypeError("compact W4A8 micro requires FP32 topk_weights")
    if not topk_ids.is_contiguous() or not topk_weights.is_contiguous():
        raise ValueError("top-k tensors must be contiguous")
    cap, k = int(max_tokens), int(a.shape[1])
    num_tokens = int(a.shape[0])
    if num_tokens > cap or topk_ids.numel() < num_tokens * num_topk:
        raise ValueError("runtime routes exceed the planned compact micro capacity")
    experts = int(alpha1.numel())
    if experts < 1 or alpha2.numel() != experts:
        raise ValueError("compact W4A8 alpha tensors must have one value per expert")
    if any(x.numel() not in (1, experts) for x in (input_scale, down_scale)):
        raise ValueError("compact W4A8 scales must be scalar or per-expert")
    w2_bytes = w2.numel() * w2.element_size()
    denom = experts * k
    if k % 256 or denom == 0 or (2 * w2_bytes) % denom:
        raise ValueError("w2 storage does not encode an exact prepared W4A8 layout")
    n = (2 * w2_bytes) // denom
    layout = _layout(cap, num_topk, k, n)
    storage = _as_bytes(scratch)
    if storage.numel() < layout["total"][1]:
        raise ValueError("scratch is smaller than micro_scratch_nbytes")

    def region(name: str) -> torch.Tensor:
        offset, size = layout[name]
        return storage.narrow(0, offset, size)

    intermediate = region("intermediate")
    projections = region("projections")
    coalesce_meta = region("coalesce_meta")
    route_outputs = region("route_outputs")
    split_k_partials = region("split_k_partials")
    split_k_arrive = region("split_k_arrive")
    if has_prequant:
        if (
            prequant_a_values.dtype != torch.uint8
            or prequant_a_scales.dtype != torch.uint8
            or not prequant_a_values.is_contiguous()
            or not prequant_a_scales.is_contiguous()
            or prequant_a_values.device != a.device
            or prequant_a_scales.device != a.device
            or prequant_a_values.numel() < num_tokens * k
            or prequant_a_scales.numel() < num_tokens * (k // 32)
        ):
            raise ValueError(
                "prequantized MXFP8 buffers must be contiguous uint8 covering [tokens, K] and [tokens, K//32]"
            )
        values = prequant_a_values
        scale_rows = prequant_a_scales
    else:
        values = region("a_values").view(cap, k)
        scale_rows = region("a_scales").view(cap, k // 32)
        scale_mma = region("a_mma_scales")
        if not fuse_input_quantization:
            if _prepared_quantize is None:
                quantize_mxfp8_rows_cute(
                    a, values, scale_rows, scale_mma, expected_m=cap
                )
            else:
                _prepared_quantize(a, values, scale_rows, scale_mma)

    compiled = _prepared_kernel or _compiled_direct_w4a8_compact(
        int(a.device.index or 0),
        cap,
        int(num_topk),
        k,
        n,
        experts,
        topk_ids.dtype,
        input_scale.numel(),
        down_scale.numel(),
        swiglu_limit,
        fast_math,
        fc1_tile_n,
        csf_inline_scales,
        fc1_max_copy_groups,
        fuse_input_quantization,
        fc1_pipeline_stages,
        coalesced,
        use_pdl,
        fc1_split_k,
        weight_pack=resolved_pack,
    )
    ids = topk_ids.reshape(-1)
    weights = topk_weights.reshape(-1)
    compiled(
        _ptr(cutlass.Uint8, values),
        _ptr(cutlass.Uint8, scale_rows),
        _ptr(cutlass.BFloat16, a, align=2),
        _ptr(cutlass.Uint32, w13),
        _ptr(cutlass.Uint32, w13_scales),
        _ptr(cutlass.Uint32, intermediate),
        _ptr(cutlass.BFloat16, projections),
        _ptr(cutlass.Int32, coalesce_meta, align=4),
        _ptr(cutlass.BFloat16, route_outputs),
        _ptr(cutlass.Float32, split_k_partials),
        _ptr(cutlass.Int32, split_k_arrive, align=4),
        _ptr(cutlass.Float32, weights, align=4),
        _ptr(
            cutlass.Int32 if ids.dtype == torch.int32 else cutlass.Int64,
            ids,
            align=4 if ids.dtype == torch.int32 else 8,
        ),
        _ptr(cutlass.Float32, alpha1),
        _ptr(cutlass.Float32, input_scale),
        _ptr(cutlass.Uint32, w2),
        _ptr(cutlass.Uint32, w2_scales),
        _ptr(cutlass.BFloat16, output),
        _ptr(cutlass.Float32, alpha2),
        _ptr(cutlass.Float32, down_scale),
        num_tokens * int(num_topk),
        0 if max_active_clusters is None else max_active_clusters,
        current_cuda_stream(),
    )
    return output


__all__ = ["micro_scratch_nbytes", "launch_w4a8_compact_micro"]
