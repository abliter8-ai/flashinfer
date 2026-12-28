"""Prepared sparse-MLA declarations and resolved prepared state."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
import os
import weakref

import torch

from b12x._lib.compile_plan import (
    compile_only_launches,
    compile_only_launches_enabled,
    load_programs,
    planning,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation.types import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparedCall,
    require_prepared,
)

from ._scratch import (
    B12XSparseMLABinding,
    B12XSparseMLAScratchCaps as Caps,
    plan_sparse_mla_scratch,
)
from .._shared.mla.decode_policy import (
    DSV4_H8_MAX_CHUNKS,
    MLA_CAND_WINDOW,
    env_dsv4_h16_native_mode,
    env_glm_h8_native_enabled,
    env_num_splits_override,
)
from .._shared.mla.traits import (
    NVFP4_LATENT_SCALE_OFFSET,
    ModelType,
    ScaleFormat,
)
from ._tuning import SparseMlaConfig, SparseMlaQuery, TUNING

_LN2 = math.log(2.0)


def _layout_for_config(caps: Caps, config: SparseMlaConfig):
    """Build the scratch plan matching one resolved SparseMlaConfig."""
    if config.use_prefill_mg:
        return plan_sparse_mla_scratch(caps, split=False)
    if caps.mode != "decode":
        if config.num_splits is None or config.num_splits <= 1:
            return plan_sparse_mla_scratch(caps, split=False)
        return plan_sparse_mla_scratch(caps, split=True, split_chunks=config.num_splits)
    return plan_sparse_mla_scratch(caps)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _sparse_mla_pdl_key(
    caps,
    ordinal,
    prefill_mg_enabled=True,
    sm_count=None,
    num_splits=None,
    dsv4_heads_per_block=None,
    native_glm_h8_override=None,
    use_prefill_mg=None,
):
    del sm_count, num_splits, dsv4_heads_per_block, native_glm_h8_override
    if use_prefill_mg is None:
        is_prefill = (
            caps is not None
            and getattr(caps, "mode", "decode") != "decode"
            and bool(prefill_mg_enabled)
        )
    else:
        is_prefill = bool(use_prefill_mg)
    return (
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_DECODE_PDL", default=True
        ),
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_DECODE_PDL", default=False
        ),
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MLA_MERGE_PDL", default=True),
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_PREFILL_PDL", default=True
        )
        if is_prefill
        else False,
    )


@program_cache(scope="preparation", context_key=_sparse_mla_pdl_key)
def compile_sparse_mla(
    caps,
    ordinal,
    prefill_mg_enabled=True,
    sm_count=None,
    num_splits=None,
    dsv4_heads_per_block=None,
    native_glm_h8_override=None,
    use_prefill_mg=None,
):
    """Extract real decode or prefill native programs from FakeTensor metadata."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention._shared.mla.prefill import resolve_active_sm_count
    from ._scratch import (
        B12XSparseMLABinding,
        _materialize_sparse_mla_scratch,
    )

    if not isinstance(caps, Caps):
        raise TypeError("sparse MLA compiler requires B12XSparseMLAScratchCaps")
    device = torch.device("cuda", ordinal)
    caps = Caps(
        **{
            name: getattr(caps, name)
            for name in Caps.__dataclass_fields__
            if name not in {"device", "cache_traits"}
        }
        | {"device": device}
    )
    resolved_use_prefill_mg = (
        (bool(prefill_mg_enabled) if caps.mode != "decode" else False)
        if use_prefill_mg is None
        else bool(use_prefill_mg)
    )
    config = SparseMlaConfig(
        num_splits=num_splits,
        dsv4_heads_per_block=dsv4_heads_per_block,
        use_prefill_mg=resolved_use_prefill_mg,
    )
    layout = _layout_for_config(caps, config).layout
    device_ctx = (
        torch.cuda.device(device) if torch.cuda.is_available() else nullcontext()
    )
    with device_ctx, FakeTensorMode(), compile_only_launches():

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        scratch = _materialize_sparse_mla_scratch(
            caps, empty((layout.nbytes,), torch.uint8), layout
        )
        rows = caps.max_q_rows
        q = empty((rows, caps.num_q_heads, caps.head_dim), caps.dtype)
        cache = empty(
            (
                max(1, caps.max_page_table_width),
                caps.page_size,
                caps.cache_record_bytes,
            ),
            caps.kv_dtype,
        )
        if caps.has_extra_cache:
            extra_cache = empty(
                (
                    max(1, caps.max_extra_width),
                    caps.extra_page_size,
                    caps.cache_record_bytes,
                ),
                caps.kv_dtype,
            )
            extra_selected_indices = empty((rows, caps.max_extra_width), torch.int32)
            extra_selected_lengths = empty((rows,), torch.int32)
        else:
            extra_cache = None
            extra_selected_indices = None
            extra_selected_lengths = None
        binding = B12XSparseMLABinding(
            scratch=scratch,
            q=q,
            selected_indices=empty((rows, caps.max_width), torch.int32),
            cache_seqlens_int32=empty((caps.max_batch,), torch.int32),
            nsa_cache_seqlens_int32=empty((rows,), torch.int32),
            model_type=caps.model_type,
            scale_format=caps.scale_format,
            cache_record_bytes=caps.cache_record_bytes,
            fp8_rope=caps.fp8_rope,
            latent_scale_per_token=caps.latent_scale_per_token,
            cache_traits=caps.cache_traits,
            kv_cache=cache,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected_indices,
            extra_selected_lengths=extra_selected_lengths,
        )
        resolved_sms = (
            int(sm_count)
            if sm_count is not None
            else (
                resolve_active_sm_count(device)
                or torch.cuda.get_device_properties(device).multi_processor_count
            )
        )
        compile_query = _query_from_caps(
            caps, FrozenMapping({"prefill_mg_enabled": prefill_mg_enabled})
        )
        if native_glm_h8_override is not None:
            compile_query = replace(
                compile_query, glm_h8_native_env=bool(native_glm_h8_override)
            )
        state = _SparseMlaState(
            caps,
            type(
                "_Layout",
                (),
                {"bind": lambda *_a, **_k: binding, "scratch_specs": lambda _s: ()},
            )(),
            compile_query,
            resolved_sms,
            config=config,
        )
        state.prime(
            binding,
            kv_cache=cache,
            extra_kv_cache=extra_cache,
            q_alignment=16,
            attention_sink=(
                empty((caps.num_q_heads,), torch.float32)
                if caps.has_attention_sink
                else None
            ),
        )
    if state.prepared is None:
        raise RuntimeError(
            "sparse MLA compile factory did not retain its decode launchers"
        )
    return state.prepared


def _glm_next_writer_pdl_key(payload, ordinal):
    from b12x.attention._shared.mla.kv_cache import _cache_writer_pdl_enabled

    slots_shape = payload.get("slots_shape")
    max_tokens = int(slots_shape[0]) if slots_shape else None
    return (_cache_writer_pdl_enabled(ordinal, num_tokens=max_tokens),)


@program_cache(scope="preparation", context_key=_glm_next_writer_pdl_key)
def compile_cache_writer(payload, ordinal):
    """Compile the exact cache writer from shape-faithful FakeTensor metadata."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention._shared.mla import kv_cache as writer

    device = torch.device("cuda", ordinal)
    with FakeTensorMode(), compile_only_launches():

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        kv_c = empty(
            tuple(payload["kv_c_shape"]), getattr(torch, payload["kv_c_dtype"])
        )
        cache = empty(
            tuple(payload["cache_shape"]), getattr(torch, payload["cache_dtype"])
        )
        slots = empty(
            tuple(payload["slots_shape"]), getattr(torch, payload["slots_dtype"])
        )
        if bool(payload["nvfp4"]):
            return {
                "writer": writer._compile_nvfp4_mla_writer(
                    kv_c,
                    kv_c,
                    cache,
                    slots,
                    True,
                    False,
                    max_tokens=int(slots.shape[0]),
                )
            }
        return {
            "writer": writer._compile_glm_next_mla_cache_writer(
                kv_c, cache, slots, max_tokens=int(slots.shape[0])
            )
        }


@program_cache(scope="preparation", context_key=_glm_next_writer_pdl_key)
def compile_glm_nsa_cache_writer(payload, ordinal):
    """Compile the 656-byte GLM_NSA cache writer from FakeTensor metadata."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention._shared.mla import kv_cache as writer

    device = torch.device("cuda", ordinal)
    with FakeTensorMode(), compile_only_launches():

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        kv_c = empty(
            tuple(payload["kv_c_shape"]), getattr(torch, payload["kv_c_dtype"])
        )
        k_pe = empty(
            tuple(payload["k_pe_shape"]), getattr(torch, payload["k_pe_dtype"])
        )
        cache = empty(
            tuple(payload["cache_shape"]), getattr(torch, payload["cache_dtype"])
        )
        slots = empty(
            tuple(payload["slots_shape"]), getattr(torch, payload["slots_dtype"])
        )
        return {
            "writer": writer._compile_glm_nsa_mla_cache_writer(
                kv_c, k_pe, cache, slots, max_tokens=int(slots.shape[0])
            )
        }


def _query_from_caps(caps: Caps, invocation: FrozenMapping) -> SparseMlaQuery:
    unknown = set(invocation) - {
        "operation",
        "cache_layout",
        "slot_dtype",
        "prefill_mg_enabled",
    }
    if unknown:
        raise ValueError(f"unsupported sparse MLA invocation fields: {sorted(unknown)}")
    raw_prefill_mg_enabled = invocation.get(
        "prefill_mg_enabled",
        os.environ.get("B12X_MLA_SM120_PREFILL_MG", "1")
        not in ("0", "false", "False", "off"),
    )
    if type(raw_prefill_mg_enabled) is not bool:
        raise TypeError("prefill_mg_enabled must be bool")
    prefill_mg_enabled = raw_prefill_mg_enabled
    default_cache_layout = (
        f"paged_dual_p{caps.extra_page_size}" if caps.has_extra_cache else "paged"
    )
    default_operation = "dual_attention" if caps.has_extra_cache else "attention"
    operation = str(invocation.get("operation", default_operation))
    forced_num_splits_env: int | None = None
    dsv4_h16_native_env: bool | None = None
    glm_h8_native_env: bool | None = None
    if caps.mode == "decode" and operation in ("attention", "dual_attention"):
        raw_splits_env = env_num_splits_override()
        forced_num_splits_env = raw_splits_env if raw_splits_env > 0 else None
        num_chunks = max(
            1,
            (int(caps.max_width) + MLA_CAND_WINDOW - 1) // MLA_CAND_WINDOW
            + (int(caps.max_extra_width) + MLA_CAND_WINDOW - 1) // MLA_CAND_WINDOW,
        )
        if (
            int(caps.model_type) == int(ModelType.DSV4)
            and int(caps.num_q_heads) > 0
            and int(caps.num_q_heads) % 16 == 0
            and num_chunks <= DSV4_H8_MAX_CHUNKS
        ):
            dsv4_h16_native_env = env_dsv4_h16_native_mode()
        if (
            int(caps.model_type) == int(ModelType.GLM_NSA)
            and int(caps.num_q_heads) == 8
            and int(caps.scale_format) != int(ScaleFormat.NVFP4_E4M3)
        ):
            glm_h8_native_env = env_glm_h8_native_enabled()
    return SparseMlaQuery(
        mode=caps.mode,
        dtype=_dtype_name(caps.dtype),
        kv_dtype=_dtype_name(caps.kv_dtype),
        num_q_heads=caps.num_q_heads,
        qk_head_dim=caps.head_dim,
        v_head_dim=caps.v_head_dim,
        max_q_rows=caps.max_q_rows,
        max_width=caps.max_width,
        page_size=caps.page_size,
        model_type=caps.model_type,
        head_major_output=caps.head_major_output,
        scale_format=caps.scale_format,
        cache_record_bytes=caps.cache_record_bytes,
        fp8_rope=bool(caps.fp8_rope),
        latent_scale_per_token=bool(caps.latent_scale_per_token),
        has_attention_sink=bool(caps.has_attention_sink),
        cache_layout=str(invocation.get("cache_layout", default_cache_layout)),
        operation=operation,
        slot_dtype=invocation.get("slot_dtype"),
        prefill_mg_enabled=prefill_mg_enabled,
        max_extra_width=caps.max_extra_width,
        max_batch=caps.max_batch,
        max_kv_rows=caps.max_kv_rows,
        max_page_table_width=caps.max_page_table_width,
        max_chunks_per_row=caps.max_chunks_per_row,
        max_q_chunks=0 if caps.max_q_chunks is None else caps.max_q_chunks,
        physical_block_size=caps.page_size,
        physical_record_width=caps.cache_record_bytes,
        forced_num_splits_env=forced_num_splits_env,
        dsv4_h16_native_env=dsv4_h16_native_env,
        glm_h8_native_env=glm_h8_native_env,
    )


def _run_glm_prefill_mg(
    caps: Caps,
    query: SparseMlaQuery,
    binding: B12XSparseMLABinding,
    *,
    kv_cache: torch.Tensor,
    extra_kv_cache: torch.Tensor | None = None,
    attention_sink: torch.Tensor | None = None,
    prepared: object | None = None,
):
    """Run partitioned MG prefill for single-bank or dual-bank ModelType.GLM_NSA."""
    from b12x.attention._shared.mla.prefill import _mg_head_partitions
    from b12x.attention._shared.mla.prefill_mg import (
        PrefillMgLaunch,
        run_unified_prefill_mg,
    )
    from b12x.attention._shared.mla.traits import ModelType

    bank_label = "dual-bank" if caps.has_extra_cache else "single-bank"
    if not query.prefill_mg_enabled:
        raise ValueError(
            f"{bank_label} GLM_NSA prefill_mg requires multi-group prefill "
            "(prefill_mg_enabled=True)"
        )
    if caps.model_type != ModelType.GLM_NSA:
        raise ValueError(
            f"{bank_label} sparse MLA prefill_mg requires ModelType.GLM_NSA, "
            f"got {caps.model_type!r}"
        )
    traits = caps.cache_traits
    rows, heads = int(binding.q.shape[0]), int(binding.q.shape[1])
    hpb = int(traits.hpb)
    partitions = _mg_head_partitions(heads, hpb)
    if not partitions:
        raise ValueError(
            f"{bank_label} GLM_NSA prefill_mg requires num_q_heads divisible by "
            f"{hpb // 2}, got {heads}"
        )
    output = (
        binding.scratch.output_buffer[:rows]
        if getattr(binding.scratch, "output_buffer", None) is not None
        else None
    )
    lse_out = (
        binding.scratch.final_lse[:rows, :heads]
        if getattr(binding.scratch, "final_lse", None) is not None
        else None
    )
    prepared_tuple = None
    if prepared is not None:
        prepared_tuple = prepared if isinstance(prepared, tuple) else (prepared,)
        if len(prepared_tuple) != len(partitions):
            raise ValueError(
                f"prepared {bank_label} prefill partition count ({len(prepared_tuple)}) "
                f"does not match resolved partitions ({len(partitions)}: {partitions})"
            )
    launches = []
    for partition_index, (mg_n_hg, active_heads, head_offset) in enumerate(partitions):
        expected_sig = (int(mg_n_hg), int(active_heads), int(head_offset))
        kwargs = dict(
            q=binding.q,
            kv_cache=kv_cache,
            topk_indices=binding.selected_indices,
            sm_scale=caps.softmax_scale,
            latent_scale=caps.latent_scale,
            page_block_size=caps.page_size,
            topk_length=binding.nsa_cache_seqlens_int32,
            attn_sink=attention_sink,
            output=output,
            lse_out=lse_out,
            compute_mode=int(traits.compute_mode),
            mg_n_hg=mg_n_hg,
            model_type=int(traits.model_type),
            scale_format=int(traits.scale_format),
            fp8_rope=bool(traits.fp8_rope),
            latent_scale_per_token=bool(traits.latent_scale_per_token),
            traits_override=traits,
        )
        if caps.has_extra_cache:
            kwargs.update(
                extra_kv_cache=extra_kv_cache,
                extra_indices=binding.extra_selected_indices,
                extra_topk_length=binding.extra_selected_lengths,
                extra_page_block_size=caps.extra_page_size,
            )
        if prepared_tuple is not None:
            part_launch = prepared_tuple[partition_index]
            actual_sig = getattr(part_launch, "_b12x_prefill_mg_partition", None)
            if actual_sig is not None and actual_sig != expected_sig:
                raise ValueError(
                    f"prepared {bank_label} prefill partition {partition_index} "
                    f"signature {actual_sig} does not match resolved {expected_sig}"
                )
            kwargs["prepared"] = part_launch
        if len(partitions) > 1 or active_heads != heads or head_offset != 0:
            kwargs.update(active_heads=active_heads, head_offset=head_offset)
        launch = run_unified_prefill_mg(**kwargs)
        if compile_only_launches_enabled() and launch is not None:
            if isinstance(launch, PrefillMgLaunch):
                launch = replace(launch, _b12x_prefill_mg_partition=expected_sig)
            else:
                setattr(launch, "_b12x_prefill_mg_partition", expected_sig)
            launches.append(launch)
    if compile_only_launches_enabled():
        return tuple(launches)
    return output, lse_out


@dataclass(frozen=True)
class _SparseMlaState:
    caps: Caps
    layout: object
    query: SparseMlaQuery
    sm_count: int
    config: SparseMlaConfig = SparseMlaConfig()
    prepared: object | None = None
    _compiled: object | None = None
    _split_arrive: torch.Tensor | None = None

    @property
    def __b12x_dependencies__(self):
        return (self._compiled, self.prepared)

    def scratch_specs(self):
        return self.layout.scratch_specs()

    def bind_for_preparation(self, **kwargs) -> B12XSparseMLABinding:
        return self.layout.bind(**kwargs)

    def bind(self, **kwargs) -> B12XSparseMLABinding:
        return self.bind_for_preparation(**kwargs)

    def _resolve_extra_kv_cache(
        self,
        binding: B12XSparseMLABinding,
        extra_kv_cache: torch.Tensor | None,
    ) -> torch.Tensor | None:
        resolved = binding.extra_kv_cache if extra_kv_cache is None else extra_kv_cache
        if self.caps.has_extra_cache:
            if (
                resolved is None
                or binding.extra_selected_indices is None
                or binding.extra_selected_lengths is None
            ):
                raise ValueError(
                    "dual-bank sparse MLA execution requires extra_kv_cache, "
                    "extra_selected_indices, and extra_selected_lengths"
                )
        elif (
            resolved is not None
            or binding.extra_selected_indices is not None
            or binding.extra_selected_lengths is not None
        ):
            raise ValueError(
                "extra_kv_cache, extra_selected_indices, and extra_selected_lengths "
                "require a dual-bank sparse MLA plan (has_extra_cache=True)"
            )
        return resolved

    def _uses_decode_kernel(self) -> bool:
        if self.config.use_prefill_mg:
            return False
        if self.caps.mode == "decode":
            return True
        return (
            self.caps.model_type == ModelType.GLM_NSA
            and self.config.num_splits is not None
        )

    def _uses_glm_prefill_mg(self) -> bool:
        return self.config.use_prefill_mg and self.caps.model_type == ModelType.GLM_NSA

    def _effective_return_lse(self) -> bool:
        return bool(self.caps.return_lse or self.caps.mode != "decode")

    def prime(
        self,
        binding: B12XSparseMLABinding,
        *,
        kv_cache,
        extra_kv_cache=None,
        attention_sink=None,
        q_alignment=None,
    ):
        """Resolve every declared launcher from this state's exact live ABI."""
        resolved_extra_kv = self._resolve_extra_kv_cache(binding, extra_kv_cache)
        device_ctx = (
            torch.cuda.device(binding.q.device)
            if binding.q.is_cuda and torch.cuda.is_available()
            else nullcontext()
        )
        with device_ctx:
            if self._uses_decode_kernel():
                from b12x.attention._shared.mla.kernel import (
                    compile_unified_decode_launch,
                    prepare_unified_decode_launch,
                )

                effective_return_lse = self._effective_return_lse()
                prepared = prepare_unified_decode_launch(
                    q_all=binding.q,
                    q_alignment=q_alignment,
                    swa_k_cache=kv_cache,
                    swa_indices=binding.selected_indices,
                    indexed_k_cache=resolved_extra_kv,
                    indexed_indices=binding.extra_selected_indices,
                    indexed_page_size=(
                        self.caps.extra_page_size if self.caps.has_extra_cache else None
                    ),
                    workspace=binding.scratch,
                    swa_page_size=self.caps.page_size,
                    sm_count=self.sm_count,
                    attn_sink=attention_sink,
                    forced_num_splits=self.config.num_splits,
                    scale_format_override=self.caps.scale_format,
                    model_type_override=self.caps.model_type,
                    fp8_rope_override=self.caps.fp8_rope,
                    latent_scale_per_token=self.caps.latent_scale_per_token,
                    dsv4_heads_per_block=self.config.dsv4_heads_per_block,
                    traits_override=self.caps.cache_traits,
                    return_lse=effective_return_lse,
                    latent_scale=self.caps.latent_scale,
                    controls=FrozenMapping(),
                    native_glm_h8_override=self.query.glm_h8_native_env,
                )
                prepared = compile_unified_decode_launch(
                    prepared=prepared,
                    q_all=binding.q,
                    swa_k_cache=kv_cache,
                    swa_indices=binding.selected_indices,
                    swa_topk_lengths=binding.nsa_cache_seqlens_int32,
                    indexed_k_cache=resolved_extra_kv,
                    indexed_indices=binding.extra_selected_indices,
                    indexed_topk_lengths=binding.extra_selected_lengths,
                    indexed_page_size=(
                        self.caps.extra_page_size if self.caps.has_extra_cache else None
                    ),
                    workspace=binding.scratch,
                    sm_scale=self.caps.softmax_scale,
                    latent_scale=self.caps.latent_scale,
                    swa_page_size=self.caps.page_size,
                    attn_sink=attention_sink,
                    return_lse=effective_return_lse,
                    lse_scale=self.caps.lse_scale,
                )
            elif self._uses_glm_prefill_mg() or self.caps.has_extra_cache:
                with compile_only_launches():
                    prepared = _run_glm_prefill_mg(
                        self.caps,
                        self.query,
                        binding,
                        kv_cache=kv_cache,
                        extra_kv_cache=resolved_extra_kv,
                        attention_sink=attention_sink,
                    )
            else:
                from b12x.attention._shared.mla.prefill import run_unified_prefill

                with compile_only_launches():
                    prepared = run_unified_prefill(
                        q=binding.q,
                        kv_cache=kv_cache,
                        topk_indices=binding.selected_indices,
                        sm_scale=self.caps.softmax_scale,
                        latent_scale=self.caps.latent_scale,
                        page_block_size=self.caps.page_size,
                        topk_length=binding.nsa_cache_seqlens_int32,
                        output=binding.scratch.output_buffer[: binding.q.shape[0]],
                        lse_out=binding.scratch.final_lse[
                            : binding.q.shape[0], : binding.q.shape[1]
                        ],
                        model_type=self.caps.model_type,
                        scale_format=self.caps.scale_format,
                        fp8_rope=self.caps.fp8_rope,
                        latent_scale_per_token=self.caps.latent_scale_per_token,
                        traits_override=self.caps.cache_traits,
                        mg_enabled=self.query.prefill_mg_enabled,
                        planned_q_rows=self.caps.max_q_rows,
                        sm_count=self.sm_count,
                    )
            if not planning() and not compile_only_launches_enabled():
                load_programs(prepared)
                if (
                    bool(getattr(prepared, "unified_fused_merge", False))
                    and self._split_arrive is None
                    and binding.q.is_cuda
                ):
                    from b12x.attention._shared.mla.kernel import (
                        shared_unified_split_arrive,
                    )

                    split_arrive = shared_unified_split_arrive(
                        binding.q.device,
                        min_slots=self.caps.max_q_rows
                        * int(getattr(prepared, "h_blocks", 1)),
                    )
                    object.__setattr__(self, "_split_arrive", split_arrive)
        object.__setattr__(self, "prepared", prepared)

    def run(
        self,
        binding: B12XSparseMLABinding,
        *,
        kv_cache,
        extra_kv_cache=None,
        attention_sink=None,
    ):
        resolved_extra_kv = self._resolve_extra_kv_cache(binding, extra_kv_cache)
        if self.prepared is None:
            # A plan materialized on first use resolves its launchers from its
            # first binding; under a kernel resolution guard this raises.
            self.prime(
                binding,
                kv_cache=kv_cache,
                extra_kv_cache=resolved_extra_kv,
                attention_sink=attention_sink,
            )
        device_ctx = (
            torch.cuda.device(binding.q.device)
            if binding.q.is_cuda and torch.cuda.is_available()
            else nullcontext()
        )
        with device_ctx:
            if self._uses_decode_kernel():
                from b12x.attention._shared.mla.kernel import (
                    run_prepared_unified_decode,
                )

                return run_prepared_unified_decode(
                    q_all=binding.q,
                    swa_k_cache=kv_cache,
                    swa_indices=binding.selected_indices,
                    swa_topk_lengths=binding.nsa_cache_seqlens_int32,
                    indexed_k_cache=resolved_extra_kv,
                    indexed_indices=binding.extra_selected_indices,
                    indexed_topk_lengths=binding.extra_selected_lengths,
                    indexed_page_size=(
                        self.caps.extra_page_size if self.caps.has_extra_cache else None
                    ),
                    workspace=binding.scratch,
                    sm_scale=self.caps.softmax_scale,
                    latent_scale=self.caps.latent_scale,
                    swa_page_size=self.caps.page_size,
                    attn_sink=attention_sink,
                    return_lse=self._effective_return_lse(),
                    lse_scale=self.caps.lse_scale,
                    prepared=self.prepared,
                    split_arrive=self._split_arrive,
                )
            if self._uses_glm_prefill_mg() or self.caps.has_extra_cache:
                result = _run_glm_prefill_mg(
                    self.caps,
                    self.query,
                    binding,
                    kv_cache=kv_cache,
                    extra_kv_cache=resolved_extra_kv,
                    attention_sink=attention_sink,
                    prepared=self.prepared,
                )
            else:
                from b12x.attention._shared.mla.prefill import run_unified_prefill

                result = run_unified_prefill(
                    q=binding.q,
                    kv_cache=kv_cache,
                    topk_indices=binding.selected_indices,
                    sm_scale=self.caps.softmax_scale,
                    latent_scale=self.caps.latent_scale,
                    page_block_size=self.caps.page_size,
                    topk_length=binding.nsa_cache_seqlens_int32,
                    output=(
                        binding.scratch.output_buffer[: binding.q.shape[0]]
                        if getattr(binding.scratch, "output_buffer", None) is not None
                        else None
                    ),
                    lse_out=(
                        binding.scratch.final_lse[
                            : binding.q.shape[0], : binding.q.shape[1]
                        ]
                        if getattr(binding.scratch, "final_lse", None) is not None
                        else None
                    ),
                    model_type=self.caps.model_type,
                    scale_format=self.caps.scale_format,
                    fp8_rope=self.caps.fp8_rope,
                    latent_scale_per_token=self.caps.latent_scale_per_token,
                    traits_override=self.caps.cache_traits,
                    prepared=self.prepared,
                    mg_enabled=self.query.prefill_mg_enabled,
                    planned_q_rows=self.caps.max_q_rows,
                    sm_count=self.sm_count,
                )
            if compile_only_launches_enabled():
                return result
            output, lse_out = result
            if self.caps.mode == "decode" and not self.caps.return_lse:
                return output
            if lse_out is not None and self.caps.lse_scale == "natural":
                lse_out.mul_(_LN2)
            return output, lse_out


class _SparseMlaBenchmarkFixture:
    """Weak-referenceable synthetic sparse-MLA fixture shared across live trials."""

    __slots__ = (
        "__weakref__",
        "q_seed",
        "q",
        "kv_cache",
        "selected_indices",
        "cache_seqlens_int32",
        "nsa_cache_seqlens_int32",
        "extra_kv_cache",
        "extra_selected_indices",
        "extra_selected_lengths",
        "attention_sink",
        "scratch",
    )

    def __init__(
        self,
        *,
        q_seed: torch.Tensor,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        selected_indices: torch.Tensor,
        cache_seqlens_int32: torch.Tensor,
        nsa_cache_seqlens_int32: torch.Tensor,
        extra_kv_cache: torch.Tensor | None,
        extra_selected_indices: torch.Tensor | None,
        extra_selected_lengths: torch.Tensor | None,
        attention_sink: torch.Tensor | None,
        scratch: tuple[torch.Tensor, ...],
    ) -> None:
        self.q_seed = q_seed
        self.q = q
        self.kv_cache = kv_cache
        self.selected_indices = selected_indices
        self.cache_seqlens_int32 = cache_seqlens_int32
        self.nsa_cache_seqlens_int32 = nsa_cache_seqlens_int32
        self.extra_kv_cache = extra_kv_cache
        self.extra_selected_indices = extra_selected_indices
        self.extra_selected_lengths = extra_selected_lengths
        self.attention_sink = attention_sink
        self.scratch = scratch


def _pack_sparse_mla_benchmark_kv_cache(
    caps: Caps,
    *,
    num_pages: int,
    device: torch.device,
    generator: torch.Generator,
    page_size: int | None = None,
) -> torch.Tensor:
    page_size = int(caps.page_size if page_size is None else page_size)
    record_bytes = int(caps.cache_record_bytes)
    cache_tokens = num_pages * page_size
    if caps.kv_dtype != torch.uint8:
        return (
            (
                torch.randn(
                    (num_pages, page_size, record_bytes),
                    dtype=torch.float32,
                    device=device,
                    generator=generator,
                )
                * 0.25
            )
            .to(caps.kv_dtype)
            .contiguous()
        )

    traits = caps.cache_traits
    assert traits is not None
    model_type = int(caps.model_type)
    scale_format = int(caps.scale_format)
    if model_type == int(ModelType.DSV4):
        from b12x.attention._shared.mla.compressed_reference import (
            pack_compressed_sparse_mla_kv_cache_reference,
        )

        k_nope = (
            torch.randn(
                (cache_tokens, int(traits.d_nope)),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            * 0.25
        )
        k_rope = (
            torch.randn(
                (cache_tokens, int(traits.d_rope)),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            * 0.25
        )
        flat = pack_compressed_sparse_mla_kv_cache_reference(
            k_nope, k_rope, page_size=page_size, num_pages=num_pages
        )
        return (
            flat[:, : page_size * record_bytes]
            .reshape(num_pages, page_size, record_bytes)
            .contiguous()
        )

    if model_type == int(ModelType.DSV41):
        from b12x.attention._shared.mla.compressed_reference import (
            pack_deepseek_v41_cache_reference,
        )

        values = (
            torch.randn(
                (cache_tokens, int(traits.d_nope)),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            * 0.25
        )
        flat = pack_deepseek_v41_cache_reference(
            values, page_size=page_size, cache_kind="swa"
        )
        return flat.reshape(num_pages, page_size, record_bytes).contiguous()

    if scale_format == int(ScaleFormat.ARBITRARY_FP32):
        from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference

        k_nope = (
            torch.randn(
                (cache_tokens, int(traits.d_nope)),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            * 0.25
        )
        k_rope = (
            torch.randn(
                (cache_tokens, int(traits.d_rope)),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            * 0.25
            if int(traits.d_rope) > 0
            else None
        )
        packed = pack_mla_kv_cache_reference(k_nope, k_rope)
        return packed.reshape(num_pages, page_size, record_bytes).contiguous()

    if scale_format == int(ScaleFormat.NVFP4_E4M3):
        nope_bytes = int(traits.d_nope) // 2
        scale_end = int(traits.kv_smem_stride)
        num_group_scales = scale_end - nope_bytes
        records = torch.zeros(
            (cache_tokens, record_bytes), dtype=torch.uint8, device=device
        )
        records[:, :nope_bytes] = torch.randint(
            0,
            256,
            (cache_tokens, nope_bytes),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )
        group_scales = (
            torch.rand(
                (cache_tokens, num_group_scales),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            * 0.5
            + 0.25
        ).to(torch.float8_e4m3fn)
        records[:, nope_bytes:scale_end] = group_scales.view(torch.uint8)
        if caps.latent_scale_per_token:
            latent_scale = torch.full(
                (cache_tokens, 1), 0.05, dtype=torch.float32, device=device
            )
            records[:, NVFP4_LATENT_SCALE_OFFSET : NVFP4_LATENT_SCALE_OFFSET + 4] = (
                latent_scale.view(torch.uint8)
            )
        if int(traits.rope_payload_bytes) > 0:
            rope_start = int(traits.rope_gmem_offset)
            rope_end = rope_start + int(traits.rope_payload_bytes)
            if traits.fp8_rope:
                rope_scale = 0.05
                rope_scale_start = int(traits.rope_scale_offset)
                records[:, rope_scale_start : rope_scale_start + 4] = torch.full(
                    (cache_tokens, 1), rope_scale, dtype=torch.float32, device=device
                ).view(torch.uint8)
                rope_q = (
                    (
                        torch.randn(
                            (cache_tokens, int(traits.d_rope)),
                            dtype=torch.float32,
                            device=device,
                            generator=generator,
                        )
                        * (0.25 / rope_scale)
                    )
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                )
                records[:, rope_start:rope_end] = rope_q.view(torch.uint8)
            else:
                rope_bf16 = (
                    torch.randn(
                        (cache_tokens, int(traits.d_rope)),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=generator,
                    )
                    * 0.25
                )
                records[:, rope_start:rope_end] = rope_bf16.view(torch.uint8)
        return records.reshape(num_pages, page_size, record_bytes).contiguous()

    raise ValueError(
        "unsupported sparse MLA cache format for synthetic benchmark fixture: "
        f"model_type={model_type}, scale_format={scale_format}"
    )


def _make_sparse_mla_benchmark_fixture(
    caps: Caps,
    *,
    device: torch.device,
    scratch_specs: tuple[object, ...],
) -> _SparseMlaBenchmarkFixture:
    rows = int(caps.max_q_rows)
    width = int(caps.max_width)
    page_size = int(caps.page_size)
    num_pages = max(1, (width + page_size - 1) // page_size)
    cache_tokens = num_pages * page_size

    gen = torch.Generator(device=device).manual_seed(2026)
    q_seed = (
        torch.randn(
            (rows, caps.num_q_heads, caps.head_dim),
            dtype=caps.dtype,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    q = q_seed.clone()
    kv_cache = _pack_sparse_mla_benchmark_kv_cache(
        caps, num_pages=num_pages, device=device, generator=gen
    )
    selected_indices = (
        torch.arange(width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, width)
        .contiguous()
    )
    cache_seqlens_int32 = torch.full(
        (int(caps.max_batch),), cache_tokens, dtype=torch.int32, device=device
    )
    nsa_cache_seqlens_int32 = torch.full(
        (rows,), width, dtype=torch.int32, device=device
    )
    if caps.has_extra_cache:
        extra_width = int(caps.max_extra_width)
        extra_page_size = int(caps.extra_page_size)
        extra_num_pages = max(1, (extra_width + extra_page_size - 1) // extra_page_size)
        extra_kv_cache = _pack_sparse_mla_benchmark_kv_cache(
            caps,
            num_pages=extra_num_pages,
            page_size=extra_page_size,
            device=device,
            generator=gen,
        )
        extra_selected_indices = (
            torch.arange(extra_width, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, extra_width)
            .contiguous()
        )
        extra_selected_lengths = torch.full(
            (rows,), extra_width, dtype=torch.int32, device=device
        )
    else:
        extra_kv_cache = None
        extra_selected_indices = None
        extra_selected_lengths = None
    attention_sink = (
        torch.zeros((caps.num_q_heads,), dtype=torch.float32, device=device)
        if caps.has_attention_sink
        else None
    )
    scratch = tuple(
        torch.zeros(spec.shape, dtype=spec.dtype, device=device)
        for spec in scratch_specs
    )
    return _SparseMlaBenchmarkFixture(
        q_seed=q_seed,
        q=q,
        kv_cache=kv_cache,
        selected_indices=selected_indices,
        cache_seqlens_int32=cache_seqlens_int32,
        nsa_cache_seqlens_int32=nsa_cache_seqlens_int32,
        extra_kv_cache=extra_kv_cache,
        extra_selected_indices=extra_selected_indices,
        extra_selected_lengths=extra_selected_lengths,
        attention_sink=attention_sink,
        scratch=scratch,
    )


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: SparseMlaConfig | None = None,
) -> Plan:
    """Declare one complete sparse-MLA route without allocating or compiling."""

    if not isinstance(caps, Caps):
        raise TypeError("plan requires sparse MLA Caps")
    invocation = FrozenMapping(invocation)
    query = _query_from_caps(caps, invocation)

    def materialize(selection, device):
        from b12x.attention._shared.mla.prefill import resolve_active_sm_count

        config = selection.config
        state_layout = _layout_for_config(caps, config)
        sm_count = resolve_active_sm_count(device)
        compiled = compile_sparse_mla(
            caps,
            device.ordinal,
            query.prefill_mg_enabled,
            sm_count,
            config.num_splits,
            config.dsv4_heads_per_block,
            query.glm_h8_native_env,
            config.use_prefill_mg,
        )
        load_programs(compiled)
        split_arrive = None
        if bool(getattr(compiled, "unified_fused_merge", False)):
            from b12x.attention._shared.mla.kernel import (
                shared_unified_split_arrive,
            )

            split_arrive = shared_unified_split_arrive(
                torch.device("cuda", device.ordinal),
                min_slots=caps.max_q_rows * int(getattr(compiled, "h_blocks", 1)),
            )
        return _SparseMlaState(
            caps,
            state_layout,
            query,
            sm_count if sm_count is not None else device.identity.sm_count,
            config=config,
            _compiled=compiled,
            _split_arrive=split_arrive,
        )

    def compile_jobs(config, device):
        from b12x.attention._shared.mla.prefill import resolve_active_sm_count

        return (
            CompileJob.create(
                "b12x.attention.sparse_mla._preparation:compile_sparse_mla",
                caps,
                CompileJob.DEVICE_ORDINAL,
                query.prefill_mg_enabled,
                resolve_active_sm_count(device),
                config.num_splits,
                config.dsv4_heads_per_block,
                query.glm_h8_native_env,
                config.use_prefill_mg,
            ),
        )

    shared_fixtures: weakref.WeakValueDictionary[
        torch.device, _SparseMlaBenchmarkFixture
    ] = weakref.WeakValueDictionary()

    def benchmark_call(state: _SparseMlaState) -> PreparedCall:
        device = torch.device(state.caps.device)
        specs = tuple(state.scratch_specs())
        fixture: _SparseMlaBenchmarkFixture | None = shared_fixtures.get(device)
        if fixture is None:
            fixture = _make_sparse_mla_benchmark_fixture(
                caps,
                device=device,
                scratch_specs=specs,
            )
            shared_fixtures[device] = fixture
        elif len(fixture.scratch) != len(specs) or any(
            buf.dtype != spec.dtype or int(buf.numel()) < int(spec.shape[0])
            for buf, spec in zip(fixture.scratch, specs)
        ):
            fixture.scratch = tuple(
                torch.zeros(spec.shape, dtype=spec.dtype, device=device)
                for spec in specs
            )

        scratch_arg = (
            fixture.scratch[0] if len(fixture.scratch) == 1 else fixture.scratch
        )
        bind_kwargs = {
            "scratch": scratch_arg,
            "q": fixture.q,
            "kv_cache": fixture.kv_cache,
            "selected_indices": fixture.selected_indices,
            "cache_seqlens_int32": fixture.cache_seqlens_int32,
            "nsa_cache_seqlens_int32": fixture.nsa_cache_seqlens_int32,
        }
        if caps.has_extra_cache:
            bind_kwargs["extra_kv_cache"] = fixture.extra_kv_cache
            bind_kwargs["extra_selected_indices"] = fixture.extra_selected_indices
            bind_kwargs["extra_selected_lengths"] = fixture.extra_selected_lengths
        runtime = state.bind(**bind_kwargs)
        scratch_views = getattr(runtime, "scratch", None)
        out_buf = (
            None
            if scratch_views is None
            else getattr(scratch_views, "output_buffer", None)
        )
        out = (
            None if out_buf is None else out_buf[: caps.max_q_rows, : caps.num_q_heads]
        )
        call_ref: weakref.ReferenceType[PreparedCall] | None = None

        def _run():
            current_fixture = fixture
            current_runtime = runtime
            if current_fixture is None or current_runtime is None:
                raise RuntimeError("sparse MLA benchmark call has been closed")
            run_kwargs = {
                "kv_cache": current_fixture.kv_cache,
                "attention_sink": current_fixture.attention_sink,
            }
            if caps.has_extra_cache:
                run_kwargs["extra_kv_cache"] = current_fixture.extra_kv_cache
            return state.run(current_runtime, **run_kwargs)

        def _produce() -> None:
            current_fixture = fixture
            if current_fixture is None:
                raise RuntimeError("sparse MLA benchmark call has been closed")
            current_fixture.q.copy_(current_fixture.q_seed)

        def _close() -> None:
            nonlocal fixture, runtime
            fixture = None
            runtime = None
            live_call = None if call_ref is None else call_ref()
            if live_call is not None:
                live_call.output = None

        call = PreparedCall(
            run=_run,
            output=out,
            produce=_produce,
            owners=(),
            close=_close,
        )
        call_ref = weakref.ref(call)
        return call

    plan_invocation = (
        FrozenMapping(
            {
                **invocation,
                "has_extra_cache": True,
                "extra_page_size": caps.extra_page_size,
                "max_extra_width": caps.max_extra_width,
            }
        )
        if caps.has_extra_cache
        else invocation
    )
    return Plan(
        contract=TUNING,
        query=query,
        invocation=plan_invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(
            scratch=_layout_for_config(caps, config).scratch_specs()
        ),
        _materialize=materialize,
        _benchmark_call=benchmark_call,
        _device=caps.device,
    )


@dataclass(frozen=True)
class _WriterState:
    kv_cache: torch.Tensor
    slot_mapping: torch.Tensor
    compiled: object
    nvfp4: bool

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    def run(self, kv_c, kv_cache, slot_mapping):
        from b12x.attention._shared.mla import kv_cache as writer

        writer._validate_glm_next_mla_cache_writer_args(kv_c, kv_cache, slot_mapping)
        if (int(kv_cache.shape[-1]) == 304) != self.nvfp4:
            raise ValueError("cache-writer record format differs from preparation")
        if int(kv_cache.shape[1]) != int(self.kv_cache.shape[1]):
            raise ValueError("cache-writer page size differs from preparation")
        if slot_mapping.dtype != self.slot_mapping.dtype:
            raise ValueError("cache-writer slot dtype differs from preparation")
        if self.nvfp4:
            args = writer._nvfp4_mla_writer_args(kv_c, kv_c, kv_cache, slot_mapping)
        else:
            args = writer._glm_next_cache_writer_args(kv_c, kv_cache, slot_mapping)
        writer.run_compiled(self.compiled, args)


def plan_cache_writer(
    kv_c,
    kv_cache,
    slot_mapping,
    *,
    k_pe=None,
    invocation: FrozenMapping = FrozenMapping(),
    override: SparseMlaConfig | None = None,
) -> Plan:
    """Declare the paged GLM_NEXT (or GLM_NSA when k_pe is given) cache writer."""
    if k_pe is not None:
        return plan_glm_nsa_cache_writer(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            invocation=invocation,
            override=override,
        )
    from b12x.attention._shared.mla import kv_cache as writer

    writer._validate_glm_next_mla_cache_writer_args(kv_c, kv_cache, slot_mapping)
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("cache-writer invocation is encoded by its tensor formats")
    record_bytes = int(kv_cache.shape[-1])
    query = SparseMlaQuery(
        mode="writer",
        dtype=_dtype_name(kv_c.dtype),
        kv_dtype=_dtype_name(kv_cache.dtype),
        num_q_heads=0,
        qk_head_dim=int(kv_c.shape[1]),
        v_head_dim=0,
        max_q_rows=int(kv_c.shape[0]),
        max_width=0,
        page_size=int(kv_cache.shape[1]),
        model_type=2,
        head_major_output=False,
        scale_format=2 if record_bytes == 304 else 1,
        cache_record_bytes=record_bytes,
        fp8_rope=False,
        latent_scale_per_token=record_bytes == 304,
        has_attention_sink=False,
        cache_layout="paged_strided",
        operation="cache_writer",
        slot_dtype=_dtype_name(slot_mapping.dtype),
        prefill_mg_enabled=False,
        max_batch=int(kv_c.shape[0]),
        max_page_table_width=int(kv_cache.shape[0]),
        physical_block_size=int(kv_cache.shape[1]),
        physical_record_width=record_bytes,
        num_cache_blocks=int(kv_cache.shape[0]),
        max_physical_records=int(kv_cache.shape[0]) * int(kv_cache.shape[1]),
    )
    payload = {
        "kv_c_shape": tuple(kv_c.shape),
        "kv_c_dtype": _dtype_name(kv_c.dtype),
        "cache_shape": tuple(kv_cache.shape),
        "cache_dtype": _dtype_name(kv_cache.dtype),
        "slots_shape": tuple(slot_mapping.shape),
        "slots_dtype": _dtype_name(slot_mapping.dtype),
        "nvfp4": record_bytes == 304,
    }

    def materialize(selection, device):
        if record_bytes == 304:
            compiled = writer._compile_nvfp4_mla_writer(
                kv_c,
                kv_c,
                kv_cache,
                slot_mapping,
                True,
                False,
                max_tokens=int(slot_mapping.shape[0]),
            )
        else:
            compiled = writer._compile_glm_next_mla_cache_writer(
                kv_c, kv_cache, slot_mapping, max_tokens=int(slot_mapping.shape[0])
            )
        load_programs(compiled)
        return _WriterState(kv_cache, slot_mapping, compiled, record_bytes == 304)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.attention.sparse_mla._preparation:compile_cache_writer",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
        _device=kv_c.device,
    )


@dataclass(frozen=True)
class _GlmNsaWriterState:
    kv_cache: torch.Tensor
    slot_mapping: torch.Tensor
    compiled: object

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    def run(self, kv_c, k_pe, kv_cache, slot_mapping):
        from b12x.attention._shared.mla import kv_cache as writer

        writer._validate_glm_nsa_mla_cache_writer_args(
            kv_c, k_pe, kv_cache, slot_mapping
        )
        if int(kv_cache.shape[1]) != int(self.kv_cache.shape[1]):
            raise ValueError("cache-writer page size differs from preparation")
        if slot_mapping.dtype != self.slot_mapping.dtype:
            raise ValueError("cache-writer slot dtype differs from preparation")
        if int(slot_mapping.shape[0]) == 0:
            return
        args = writer._glm_nsa_cache_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
        writer.run_compiled(self.compiled, args)


def plan_glm_nsa_cache_writer(
    kv_c,
    k_pe,
    kv_cache,
    slot_mapping,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: SparseMlaConfig | None = None,
) -> Plan:
    """Declare the 656-byte FP8 + BF16 RoPE GLM_NSA paged cache-writer plan."""
    from b12x.attention._shared.mla import kv_cache as writer
    from b12x.attention._shared.mla.traits import ModelType, ScaleFormat

    writer._validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("cache-writer invocation is encoded by its tensor formats")
    record_bytes = int(kv_cache.shape[-1])
    query = SparseMlaQuery(
        mode="writer",
        dtype=_dtype_name(kv_c.dtype),
        kv_dtype=_dtype_name(kv_cache.dtype),
        num_q_heads=0,
        qk_head_dim=int(kv_c.shape[1]) + int(k_pe.shape[1]),
        v_head_dim=0,
        max_q_rows=int(kv_c.shape[0]),
        max_width=0,
        page_size=int(kv_cache.shape[1]),
        model_type=int(ModelType.GLM_NSA),
        head_major_output=False,
        scale_format=int(ScaleFormat.ARBITRARY_FP32),
        cache_record_bytes=record_bytes,
        fp8_rope=False,
        latent_scale_per_token=False,
        has_attention_sink=False,
        cache_layout="paged_strided",
        operation="glm_nsa_cache_writer",
        slot_dtype=_dtype_name(slot_mapping.dtype),
        prefill_mg_enabled=False,
        max_batch=int(kv_c.shape[0]),
        max_page_table_width=int(kv_cache.shape[0]),
        physical_block_size=int(kv_cache.shape[1]),
        physical_record_width=record_bytes,
        num_cache_blocks=int(kv_cache.shape[0]),
        max_physical_records=int(kv_cache.shape[0]) * int(kv_cache.shape[1]),
    )
    payload = {
        "kv_c_shape": tuple(kv_c.shape),
        "kv_c_dtype": _dtype_name(kv_c.dtype),
        "k_pe_shape": tuple(k_pe.shape),
        "k_pe_dtype": _dtype_name(k_pe.dtype),
        "cache_shape": tuple(kv_cache.shape),
        "cache_dtype": _dtype_name(kv_cache.dtype),
        "slots_shape": tuple(slot_mapping.shape),
        "slots_dtype": _dtype_name(slot_mapping.dtype),
        "nvfp4": False,
    }

    def materialize(selection, device):
        del selection, device
        compiled = writer._compile_glm_nsa_mla_cache_writer(
            kv_c, k_pe, kv_cache, slot_mapping, max_tokens=int(slot_mapping.shape[0])
        )
        load_programs(compiled)
        return _GlmNsaWriterState(kv_cache, slot_mapping, compiled)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.attention.sparse_mla._preparation:compile_glm_nsa_cache_writer",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
        _device=kv_c.device,
    )


def state(plan, *, device=None) -> _SparseMlaState:
    return require_prepared(plan, TUNING.component_id, device)


def bind(plan, **kwargs) -> B12XSparseMLABinding:
    """Bind caller-owned storage to a published plan only."""
    return state(plan).bind_for_preparation(**kwargs)


def run(
    *,
    plan,
    binding: B12XSparseMLABinding,
    kv_cache=None,
    extra_kv_cache=None,
    attention_sink=None,
):
    """Run the resident launchers held by a published plan."""
    prepared_state = state(plan, device=binding.q.device)
    return prepared_state.run(
        binding,
        kv_cache=binding.kv_cache if kv_cache is None else kv_cache,
        extra_kv_cache=(
            binding.extra_kv_cache if extra_kv_cache is None else extra_kv_cache
        ),
        attention_sink=attention_sink,
    )


def writer_state(plan, *, device=None) -> _WriterState:
    resolved = require_prepared(plan, TUNING.component_id, device)
    if not isinstance(resolved, _WriterState):
        raise ValueError("GLM_NEXT cache write requires a plan from plan_cache_writer")
    return resolved


def glm_nsa_writer_state(plan, *, device=None) -> _GlmNsaWriterState:
    resolved = require_prepared(plan, TUNING.component_id, device)
    if not isinstance(resolved, _GlmNsaWriterState):
        raise ValueError(
            "GLM_NSA cache write requires a plan from plan_glm_nsa_cache_writer"
        )
    return resolved


__all__ = [
    "bind",
    "compile_glm_nsa_cache_writer",
    "compile_sparse_mla",
    "glm_nsa_writer_state",
    "plan",
    "plan_cache_writer",
    "plan_glm_nsa_cache_writer",
    "run",
    "state",
    "writer_state",
]
