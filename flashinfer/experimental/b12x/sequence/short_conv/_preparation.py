"""Metadata compilation and retained raw-convolution pipeline launches."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
import triton
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    materialize_scratch_view,
)
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._tuning import (
    OPERANDS,
    SCALAR_COUNTS,
    TUNING,
    ShortConvConfig,
    ShortConvQuery,
)

_SCRATCH = frozenset(("gathered_state", "request_ids"))
_BOOL = frozenset(("state_is_fresh", "request_is_prefill"))
_I32 = frozenset(
    ("query_start_loc", "num_accepted_tokens", "num_seqs", "num_tokens", "request_ids")
)


def _alignment(tensor):
    if tensor is None:
        return 16
    pointer = tensor.data_ptr()
    return min(16, pointer & -pointer) if pointer else 16


def invocation_from_tensors(*, conv_state, scratch=None, **tensors):
    tensors = {"conv_bias": None, **tensors, "conv_state": conv_state}
    if tensors.get("request_is_prefill") is None:
        tensors["request_is_prefill"] = tensors["state_is_fresh"]
    missing = set(OPERANDS) - _SCRATCH - tensors.keys()
    if missing:
        raise ValueError(
            f"short convolution invocation is missing {', '.join(sorted(missing))}"
        )
    alignment = 16
    if scratch is not None:
        if isinstance(scratch, Mapping):
            scratch = scratch["short_conv"]
        elif isinstance(scratch, Sequence) and not isinstance(scratch, torch.Tensor):
            if len(scratch) != 1:
                raise ValueError("short convolution requires one scratch buffer")
            scratch = scratch[0]
        alignment = _alignment(scratch)
    return FrozenMapping(
        {
            "bias_dtype": None
            if tensors["conv_bias"] is None
            else str(tensors["conv_bias"].dtype).removeprefix("torch."),
            "weight_dtype": str(tensors["conv_weight"].dtype).removeprefix("torch."),
            "state_strides": tuple(conv_state.stride()),
            "input_row_stride": tensors["x"].stride(0),
            "input_alignments": tuple(
                alignment
                if name in _SCRATCH
                else 4
                if name in SCALAR_COUNTS
                else _alignment(tensors[name])
                for name in OPERANDS
            ),
        }
    )


@dataclass(frozen=True)
class _CompilePointer:
    dtype: torch.dtype
    alignment: int

    def data_ptr(self):
        return self.alignment


def _compile_query_payload(query: ShortConvQuery) -> dict[str, object]:
    return {
        name: value
        for name, value in TUNING.encode_query(query).items()
        if name != "autotune_effort"
    }


def _state_args(q: ShortConvQuery, block_c: int):
    return (
        q.channels,
        q.state_length,
        q.state_capacity,
        *q.state_strides,
        q.max_speculative_tokens,
        q.mode == "decode",
        q.mode == "mixed",
        block_c,
    )


def _speculative_args(q: ShortConvQuery, block_c: int):
    return (
        q.channels,
        q.state_length,
        q.state_capacity,
        *q.state_strides,
        q.max_speculative_tokens,
        q.kernel_size,
        q.dilation,
        q.input_row_stride,
        q.max_seqs,
        q.max_tokens,
        block_c,
    )


_CUTE_SPEC_ID = "sequence.short_conv.speculative_decode"
_CUTE_SPEC_VERSION = 3


def _cute_spec_ptr_specs(q: ShortConvQuery):
    align_map = dict(zip(OPERANDS, q.input_alignments))
    w_type = cutlass.Float32 if q.weight_dtype == "float32" else cutlass.BFloat16
    b_type = cutlass.Float32 if q.bias_dtype == "float32" else cutlass.BFloat16
    return (
        ("x", cutlass.BFloat16, align_map["x"]),
        ("conv_weight", w_type, align_map["conv_weight"]),
        ("query_start_loc", cutlass.Int32, align_map["query_start_loc"]),
        ("state_slot_ids", cutlass.Int64, align_map["state_slot_ids"]),
        ("state_is_fresh", cutlass.Uint8, 1),
        ("num_accepted_tokens", cutlass.Int32, align_map["num_accepted_tokens"]),
        ("num_seqs", cutlass.Int32, align_map["num_seqs"]),
        ("num_tokens", cutlass.Int32, align_map["num_tokens"]),
        ("conv_state", cutlass.BFloat16, align_map["conv_state"]),
        ("out", cutlass.BFloat16, align_map["out"]),
        (
            "conv_bias",
            b_type,
            align_map["conv_bias"] if q.bias_dtype is not None else 16,
        ),
    )


def _state_num_warps(config: ShortConvConfig) -> int:
    return min(config.num_warps, max(1, config.block_c // 32))


@program_cache(scope="preparation")
def compile_pipeline(payload, config_payload, ordinal):
    from .. import _short_conv as kernels

    q = ShortConvQuery(**dict(payload), autotune_effort="default")
    c = ShortConvConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(q, None)
    TUNING.validate_config(q, c, None)
    p = {
        name: None
        if name == "conv_bias" and q.bias_dtype is None
        else _CompilePointer(
            torch.bool
            if name in _BOOL
            else torch.int32
            if name in _I32
            else torch.int64
            if name == "state_slot_ids"
            else getattr(torch, q.weight_dtype)
            if name == "conv_weight"
            else getattr(torch, q.bias_dtype)
            if name == "conv_bias"
            else torch.bfloat16,
            alignment,
        )
        for name, alignment in zip(OPERANDS, q.input_alignments)
    }
    channel_grid = triton.cdiv(q.channels, c.block_c)
    token_tiles = triton.cdiv(q.max_tokens, c.token_block)
    with torch.cuda.device(ordinal):
        if c.backend == "cute":
            from ._cute_kernel import SpeculativeDecodeShortConvKernel

            align_map = dict(zip(OPERANDS, q.input_alignments))
            kernel = SpeculativeDecodeShortConvKernel(
                channels=q.channels,
                kernel_size=q.kernel_size,
                dilation=q.dilation,
                state_length=q.state_length,
                state_capacity=q.state_capacity,
                stride_state_slot=q.state_strides[0],
                max_speculative=q.max_speculative_tokens,
                input_row_stride=q.input_row_stride,
                max_seqs=q.max_seqs,
                max_tokens=q.max_tokens,
                round_before_silu=q.round_before_silu,
                weight_is_fp32=q.weight_dtype == "float32",
                has_bias=q.bias_dtype is not None,
                bias_is_fp32=q.bias_dtype == "float32",
                state_align16=align_map["conv_state"] >= 16,
                w_align16=align_map["conv_weight"] >= 16,
                qsl_align8=align_map["query_start_loc"] >= 8,
                block_c=c.block_c,
            )
            fake_ptrs = tuple(
                make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=align)
                for _, dt, align in _cute_spec_ptr_specs(q)
            )
            key = (
                q.channels,
                q.kernel_size,
                q.dilation,
                q.state_strides[0],
                q.max_speculative_tokens,
                q.input_row_stride,
                q.max_seqs,
                q.max_tokens,
                q.round_before_silu,
                q.weight_dtype,
                q.bias_dtype,
                align_map["conv_state"] >= 16,
                align_map["conv_weight"] >= 16,
                align_map["query_start_loc"] >= 8,
                c.block_c,
            )
            compiled = b12x_compile(
                kernel,
                *fake_ptrs,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    _CUTE_SPEC_ID, _CUTE_SPEC_VERSION, key
                ),
            )
            return (compiled,)
        if q.mode == "decode" and q.max_speculative_tokens > 0:
            return (
                kernels._speculative_decode_short_conv_kernel.warmup(
                    *(
                        p[name]
                        for name in (
                            "x",
                            "conv_weight",
                            "query_start_loc",
                            "state_slot_ids",
                            "state_is_fresh",
                            "num_accepted_tokens",
                            "num_seqs",
                            "num_tokens",
                            "conv_state",
                            "out",
                        )
                    ),
                    *_speculative_args(q, c.block_c),
                    conv_bias_ptr=p["conv_bias"],
                    ROUND_CONV=q.round_before_silu,
                    num_warps=c.num_warps,
                    grid=(q.max_seqs + 1, channel_grid),
                ),
            )
        if q.mode == "decode" and q.max_speculative_tokens == 0:
            return (
                kernels._decode_short_conv_kernel.warmup(
                    *(
                        p[name]
                        for name in (
                            "x",
                            "conv_weight",
                            "query_start_loc",
                            "state_slot_ids",
                            "state_is_fresh",
                            "num_seqs",
                            "num_tokens",
                            "conv_state",
                            "out",
                        )
                    ),
                    q.channels,
                    q.kernel_size,
                    q.dilation,
                    q.input_row_stride,
                    q.state_strides[0],
                    c.block_c,
                    conv_bias_ptr=p["conv_bias"],
                    ROUND_CONV=q.round_before_silu,
                    num_warps=c.num_warps,
                    grid=(q.max_tokens, channel_grid),
                ),
            )
        state_warps = _state_num_warps(c)
        return (
            kernels._request_ids_kernel.warmup(
                p["query_start_loc"],
                p["num_seqs"],
                p["num_tokens"],
                p["request_ids"],
                q.max_tokens,
                num_warps=1,
                grid=(q.max_tokens,),
            ),
            kernels._prepare_history_kernel.warmup(
                p["conv_state"],
                p["state_slot_ids"],
                p["state_is_fresh"],
                p["num_accepted_tokens"],
                p["request_is_prefill"],
                p["num_seqs"],
                p["gathered_state"],
                *_state_args(q, c.block_c),
                num_warps=state_warps,
                grid=(q.max_seqs, channel_grid),
            ),
            kernels._short_conv_tiled_kernel.warmup(
                p["x"],
                p["gathered_state"],
                p["conv_weight"],
                p["query_start_loc"],
                p["request_ids"],
                p["state_slot_ids"],
                p["num_tokens"],
                p["out"],
                q.channels,
                q.state_length,
                q.kernel_size,
                q.dilation,
                c.block_c,
                q.input_row_stride,
                c.token_block,
                q.max_tokens,
                conv_bias_ptr=p["conv_bias"],
                ROUND_CONV=q.round_before_silu,
                num_warps=c.num_warps,
                grid=(token_tiles, channel_grid),
            )
            if c.token_block > 1
            else kernels._short_conv_kernel.warmup(
                p["x"],
                p["gathered_state"],
                p["conv_weight"],
                p["query_start_loc"],
                p["request_ids"],
                p["state_slot_ids"],
                p["num_tokens"],
                p["out"],
                q.channels,
                q.state_length,
                q.kernel_size,
                q.dilation,
                c.block_c,
                False,
                q.input_row_stride,
                conv_bias_ptr=p["conv_bias"],
                ROUND_CONV=q.round_before_silu,
                num_warps=c.num_warps,
                grid=(q.max_tokens, channel_grid),
            ),
            kernels._update_state_kernel.warmup(
                p["x"],
                p["gathered_state"],
                p["query_start_loc"],
                p["state_slot_ids"],
                p["request_is_prefill"],
                p["num_seqs"],
                p["conv_state"],
                *_state_args(q, c.block_c),
                q.input_row_stride,
                num_warps=state_warps,
                grid=(q.max_seqs, channel_grid),
            ),
        )


def _scratch_layout(query, device):
    ids_offset = align_up(
        query.max_seqs * query.channels * query.state_length * 2,
        SCRATCH_ALIGN_BYTES,
    )
    spec = scratch_buffer_spec(
        "short_conv",
        nbytes=ids_offset + query.max_tokens * 4,
        device=device,
    )
    return ids_offset, spec


@dataclass(frozen=True)
class PreparedShortConv:
    query: ShortConvQuery
    device: torch.device
    programs: tuple
    config: ShortConvConfig

    def _check(self, tensors):
        for name, tensor, alignment in zip(
            OPERANDS, tensors, self.query.input_alignments
        ):
            if name == "conv_bias" and tensor is None and self.query.bias_dtype is None:
                continue
            if (
                tensor is None
                or tensor.device != self.device
                or _alignment(tensor) < alignment
            ):
                raise ValueError(
                    f"short convolution {name} device/alignment differs from preparation"
                )
        if tensors[0].stride() != (self.query.input_row_stride, 1):
            raise ValueError("short convolution input strides differ from preparation")
        if tuple(tensors[9].stride()) != self.query.state_strides:
            raise ValueError(
                "short convolution history strides differ from preparation"
            )

    def bind(
        self,
        *,
        plan,
        scratch,
        x,
        conv_weight,
        query_start_loc,
        state_slot_ids,
        state_is_fresh,
        num_accepted_tokens,
        num_seqs,
        num_tokens,
        conv_state,
        out,
        request_is_prefill=None,
        conv_bias=None,
    ):
        from ..ple._contracts import (
            _require_conv_state_tensor,
            _require_mutation_alias_contract,
            _require_tensor,
        )
        from .api import Binding

        q = self.query
        ids_offset, spec = _scratch_layout(q, self.device)
        storage = scratch_tensor(scratch, (spec,), owner="short convolution")
        gathered, _ = materialize_scratch_view(
            storage,
            offset_bytes=0,
            shape=(q.max_seqs, q.channels, q.state_length),
            dtype=torch.bfloat16,
        )
        ids, _ = materialize_scratch_view(
            storage,
            offset_bytes=ids_offset,
            shape=(q.max_tokens,),
            dtype=torch.int32,
        )
        if q.mode == "mixed":
            if request_is_prefill is None:
                raise ValueError("mixed convolution requires request_is_prefill")
        elif request_is_prefill is not None:
            raise ValueError("request_is_prefill requires a mixed convolution plan")
        else:
            request_is_prefill = state_is_fresh
        tensors = dict(
            x=x,
            conv_weight=conv_weight,
            query_start_loc=query_start_loc,
            state_slot_ids=state_slot_ids,
            state_is_fresh=state_is_fresh,
            num_accepted_tokens=num_accepted_tokens,
            request_is_prefill=request_is_prefill,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_state,
            out=out,
            gathered_state=gathered,
            request_ids=ids,
            conv_bias=conv_bias,
        )
        shapes = {
            "x": (q.max_tokens, q.channels),
            "out": (q.max_tokens, q.channels),
            "conv_weight": (q.channels, q.kernel_size),
            "conv_bias": (q.channels,),
            "query_start_loc": (q.max_seqs + 1,),
            "num_seqs": (1,),
            "num_tokens": (1,),
        }
        for name in OPERANDS:
            if name == "conv_bias" and q.bias_dtype is None:
                if conv_bias is not None:
                    raise ValueError(
                        "bias was not declared during short convolution preparation"
                    )
                continue
            if name in _SCRATCH or name in ("conv_state", "x"):
                continue
            dtype = (
                torch.bool
                if name in _BOOL
                else torch.int32
                if name in _I32
                else torch.int64
                if name == "state_slot_ids"
                else getattr(torch, q.weight_dtype)
                if name == "conv_weight"
                else getattr(torch, q.bias_dtype)
                if name == "conv_bias"
                else torch.bfloat16
            )
            _require_tensor(
                name,
                tensors[name],
                shape=shapes.get(name, (q.max_seqs,)),
                dtype=dtype,
                device=self.device,
            )
        if (
            x.shape != shapes["x"]
            or x.dtype != torch.bfloat16
            or x.device != self.device
        ):
            raise ValueError(
                "short convolution input must match declared BF16 shape and device"
            )
        _require_conv_state_tensor(
            conv_state,
            shape=(q.max_state_slots, q.channels, q.state_capacity),
            dtype=torch.bfloat16,
            device=self.device,
        )
        _require_mutation_alias_contract(
            mutable=(("scratch", storage), ("conv_state", conv_state), ("out", out)),
            read_only=tuple(
                (name, tensors[name])
                for name in OPERANDS
                if name not in _SCRATCH
                and name not in ("conv_state", "out")
                and tensors[name] is not None
            ),
        )
        self._check(tuple(tensors[name] for name in OPERANDS))
        return Binding(plan=plan, scratch=storage, **tensors)

    def run(self, binding):
        self.run_tensors(*(getattr(binding, name) for name in OPERANDS))
        return binding.out

    def run_tensors(
        self,
        x,
        conv_weight,
        query_start_loc,
        state_slot_ids,
        state_is_fresh,
        num_accepted_tokens,
        request_is_prefill,
        num_seqs,
        num_tokens,
        conv_state,
        out,
        gathered_state,
        request_ids,
        conv_bias,
    ):
        self._check(
            (
                x,
                conv_weight,
                query_start_loc,
                state_slot_ids,
                state_is_fresh,
                num_accepted_tokens,
                request_is_prefill,
                num_seqs,
                num_tokens,
                conv_state,
                out,
                gathered_state,
                request_ids,
                conv_bias,
            )
        )
        q, p = self.query, self.programs
        c = self.config
        channels = triton.cdiv(q.channels, c.block_c)
        with torch.cuda.device(self.device):
            if c.backend == "cute":
                tensor_map = {
                    "x": x,
                    "conv_weight": conv_weight,
                    "query_start_loc": query_start_loc,
                    "state_slot_ids": state_slot_ids,
                    "state_is_fresh": state_is_fresh,
                    "num_accepted_tokens": num_accepted_tokens,
                    "num_seqs": num_seqs,
                    "num_tokens": num_tokens,
                    "conv_state": conv_state,
                    "out": out,
                    "conv_bias": x if conv_bias is None else conv_bias,
                }
                ptrs = tuple(
                    make_ptr(
                        dt,
                        tensor_map[name].data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=align,
                    )
                    for name, dt, align in _cute_spec_ptr_specs(q)
                )
                run_compiled(p[0], (*ptrs, current_cuda_stream()))
                return
            if q.mode == "decode" and q.max_speculative_tokens > 0:
                p[0][(q.max_seqs + 1, channels, 1)](
                    x,
                    conv_weight,
                    query_start_loc,
                    state_slot_ids,
                    state_is_fresh,
                    num_accepted_tokens,
                    num_seqs,
                    num_tokens,
                    conv_state,
                    out,
                    *_speculative_args(q, c.block_c),
                    conv_bias,
                    q.round_before_silu,
                )
                return
            if q.mode == "decode" and q.max_speculative_tokens == 0:
                p[0][(q.max_tokens, channels, 1)](
                    x,
                    conv_weight,
                    query_start_loc,
                    state_slot_ids,
                    state_is_fresh,
                    num_seqs,
                    num_tokens,
                    conv_state,
                    out,
                    q.channels,
                    q.kernel_size,
                    q.dilation,
                    q.input_row_stride,
                    q.state_strides[0],
                    c.block_c,
                    conv_bias,
                    q.round_before_silu,
                )
                return
            p[0][(q.max_tokens, 1, 1)](
                query_start_loc,
                num_seqs,
                num_tokens,
                request_ids,
                q.max_tokens,
            )
            p[1][(q.max_seqs, channels, 1)](
                conv_state,
                state_slot_ids,
                state_is_fresh,
                num_accepted_tokens,
                request_is_prefill,
                num_seqs,
                gathered_state,
                *_state_args(q, c.block_c),
            )
            token_block = c.token_block
            if token_block > 1:
                p[2][(triton.cdiv(q.max_tokens, token_block), channels, 1)](
                    x,
                    gathered_state,
                    conv_weight,
                    query_start_loc,
                    request_ids,
                    state_slot_ids,
                    num_tokens,
                    out,
                    q.channels,
                    q.state_length,
                    q.kernel_size,
                    q.dilation,
                    c.block_c,
                    q.input_row_stride,
                    token_block,
                    q.max_tokens,
                    conv_bias,
                    q.round_before_silu,
                )
            else:
                p[2][(q.max_tokens, channels, 1)](
                    x,
                    gathered_state,
                    conv_weight,
                    query_start_loc,
                    request_ids,
                    state_slot_ids,
                    num_tokens,
                    out,
                    q.channels,
                    q.state_length,
                    q.kernel_size,
                    q.dilation,
                    c.block_c,
                    False,
                    q.input_row_stride,
                    conv_bias,
                    q.round_before_silu,
                )
            p[3][(q.max_seqs, channels, 1)](
                x,
                gathered_state,
                query_start_loc,
                state_slot_ids,
                request_is_prefill,
                num_seqs,
                conv_state,
                *_state_args(q, c.block_c),
                q.input_row_stride,
            )


def make_plan(caps, *, invocation=None, override=None):
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be short_conv.Caps")
    invocation = FrozenMapping(invocation or {})
    if set(invocation) - {
        "state_strides",
        "input_alignments",
        "input_row_stride",
        "weight_dtype",
        "bias_dtype",
    }:
        raise ValueError("unknown short convolution invocation metadata")
    query = ShortConvQuery(
        **{
            name: getattr(caps, name)
            for name in Caps.__dataclass_fields__
            if name != "device"
        },
        **dict(invocation),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        del detected
        return (
            CompileJob.create(
                "b12x.sequence.short_conv._preparation:compile_pipeline",
                _compile_query_payload(query),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, detected):
        del config
        _, spec = _scratch_layout(query, torch.device("cuda", detected.ordinal))
        return MemoryRequirements(scratch=(spec,))

    def materialize(selection, detected):
        programs = compile_pipeline(
            _compile_query_payload(query),
            selection.config.to_dict(),
            detected.ordinal,
        )
        load_programs(programs)
        state = PreparedShortConv(
            query,
            torch.device("cuda", detected.ordinal),
            programs,
            config=selection.config,
        )
        if selection.config.backend == "cute":
            return attach_programs(state, *programs)
        return state

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=False,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=memory,
        _materialize=materialize,
    )
