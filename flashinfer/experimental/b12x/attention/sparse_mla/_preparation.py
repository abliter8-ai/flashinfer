"""Prepared sparse-MLA declarations and resolved prepared state."""

from __future__ import annotations

from dataclasses import dataclass, replace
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


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _sparse_mla_pdl_key(caps, ordinal, prefill_mg_enabled=True, *_extra):
    del caps, prefill_mg_enabled, _extra
    return (
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_DECODE_PDL", default=True
        ),
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_MLA_DECODE_PDL", default=False
        ),
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MLA_MERGE_PDL", default=True),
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
):
    """Extract real decode or prefill native programs from FakeTensor metadata."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.attention._shared.mla.prefill import resolve_active_sm_count
    from ._scratch import (
        B12XSparseMLABinding,
        _materialize_sparse_mla_scratch,
        _sparse_mla_scratch_layout,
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
    layout = _sparse_mla_scratch_layout(caps)
    with FakeTensorMode(), compile_only_launches():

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
            kv_cache=cache,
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
            config=SparseMlaConfig(
                num_splits=num_splits,
                dsv4_heads_per_block=dsv4_heads_per_block,
            ),
        )
        state.prime(
            binding,
            kv_cache=cache,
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
    operation = str(invocation.get("operation", "attention"))
    forced_num_splits_env: int | None = None
    dsv4_h16_native_env: bool | None = None
    glm_h8_native_env: bool | None = None
    if caps.mode == "decode" and operation == "attention":
        raw_splits_env = env_num_splits_override()
        forced_num_splits_env = raw_splits_env if raw_splits_env > 0 else None
        num_chunks = max(
            1, (int(caps.max_width) + MLA_CAND_WINDOW - 1) // MLA_CAND_WINDOW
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
        cache_layout=str(invocation.get("cache_layout", "paged")),
        operation=operation,
        slot_dtype=invocation.get("slot_dtype"),
        prefill_mg_enabled=prefill_mg_enabled,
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

    def prime(
        self,
        binding: B12XSparseMLABinding,
        *,
        kv_cache,
        attention_sink=None,
        q_alignment=None,
    ):
        """Resolve every declared launcher from this state's exact live ABI."""
        if self.caps.mode == "decode":
            from b12x.attention._shared.mla.kernel import (
                compile_unified_decode_launch,
                prepare_unified_decode_launch,
            )

            prepared = prepare_unified_decode_launch(
                q_all=binding.q,
                q_alignment=q_alignment,
                swa_k_cache=kv_cache,
                swa_indices=binding.selected_indices,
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
                return_lse=self.caps.return_lse,
                controls=FrozenMapping(),
                native_glm_h8_override=self.query.glm_h8_native_env,
            )
            prepared = compile_unified_decode_launch(
                prepared=prepared,
                q_all=binding.q,
                swa_k_cache=kv_cache,
                swa_indices=binding.selected_indices,
                swa_topk_lengths=binding.nsa_cache_seqlens_int32,
                workspace=binding.scratch,
                sm_scale=self.caps.softmax_scale,
                swa_page_size=self.caps.page_size,
                attn_sink=attention_sink,
                return_lse=self.caps.return_lse,
                lse_scale=self.caps.lse_scale,
            )
        else:
            from b12x.attention._shared.mla.prefill import run_unified_prefill

            with compile_only_launches():
                prepared = run_unified_prefill(
                    q=binding.q,
                    kv_cache=kv_cache,
                    topk_indices=binding.selected_indices,
                    sm_scale=self.caps.softmax_scale,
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

    def run(self, binding: B12XSparseMLABinding, *, kv_cache, attention_sink=None):
        if self.prepared is None:
            # A plan materialized on first use resolves its launchers from its
            # first binding; under a kernel resolution guard this raises.
            self.prime(binding, kv_cache=kv_cache, attention_sink=attention_sink)
        if self.caps.mode == "decode":
            from b12x.attention._shared.mla.kernel import run_prepared_unified_decode

            return run_prepared_unified_decode(
                q_all=binding.q,
                swa_k_cache=kv_cache,
                swa_indices=binding.selected_indices,
                swa_topk_lengths=binding.nsa_cache_seqlens_int32,
                workspace=binding.scratch,
                sm_scale=self.caps.softmax_scale,
                swa_page_size=self.caps.page_size,
                attn_sink=attention_sink,
                return_lse=self.caps.return_lse,
                lse_scale=self.caps.lse_scale,
                prepared=self.prepared,
                split_arrive=self._split_arrive,
            )
        from b12x.attention._shared.mla.prefill import run_unified_prefill

        return run_unified_prefill(
            q=binding.q,
            kv_cache=kv_cache,
            topk_indices=binding.selected_indices,
            sm_scale=self.caps.softmax_scale,
            page_block_size=self.caps.page_size,
            topk_length=binding.nsa_cache_seqlens_int32,
            output=(
                binding.scratch.output_buffer[: binding.q.shape[0]]
                if getattr(binding.scratch, "output_buffer", None) is not None
                else None
            ),
            lse_out=(
                binding.scratch.final_lse[: binding.q.shape[0], : binding.q.shape[1]]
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
        attention_sink: torch.Tensor | None,
        scratch: tuple[torch.Tensor, ...],
    ) -> None:
        self.q_seed = q_seed
        self.q = q
        self.kv_cache = kv_cache
        self.selected_indices = selected_indices
        self.cache_seqlens_int32 = cache_seqlens_int32
        self.nsa_cache_seqlens_int32 = nsa_cache_seqlens_int32
        self.attention_sink = attention_sink
        self.scratch = scratch


def _pack_sparse_mla_benchmark_kv_cache(
    caps: Caps,
    *,
    num_pages: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    page_size = int(caps.page_size)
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
    attention_sink = (
        torch.zeros((caps.num_q_heads,), dtype=torch.float32, device=device)
        if caps.has_attention_sink and caps.mode == "decode"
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
    layout = plan_sparse_mla_scratch(caps)

    def materialize(selection, device):
        from b12x.attention._shared.mla.prefill import resolve_active_sm_count

        config = selection.config
        sm_count = resolve_active_sm_count(device)
        compiled = compile_sparse_mla(
            caps,
            device.ordinal,
            query.prefill_mg_enabled,
            sm_count,
            config.num_splits,
            config.dsv4_heads_per_block,
            query.glm_h8_native_env,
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
            layout,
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
            ),
        )

    shared_fixtures: weakref.WeakValueDictionary[
        tuple[object, ...], _SparseMlaBenchmarkFixture
    ] = weakref.WeakValueDictionary()

    def benchmark_call(state: _SparseMlaState) -> PreparedCall:
        device = torch.device(state.caps.device)
        specs = tuple(state.scratch_specs())
        scratch_key = tuple((tuple(spec.shape), spec.dtype) for spec in specs)
        fixture_key = (device, scratch_key)
        fixture: _SparseMlaBenchmarkFixture | None = shared_fixtures.get(fixture_key)
        if fixture is None:
            fixture = _make_sparse_mla_benchmark_fixture(
                caps,
                device=device,
                scratch_specs=specs,
            )
            shared_fixtures[fixture_key] = fixture

        scratch_arg = (
            fixture.scratch[0] if len(fixture.scratch) == 1 else fixture.scratch
        )
        runtime = state.bind(
            scratch=scratch_arg,
            q=fixture.q,
            kv_cache=fixture.kv_cache,
            selected_indices=fixture.selected_indices,
            cache_seqlens_int32=fixture.cache_seqlens_int32,
            nsa_cache_seqlens_int32=fixture.nsa_cache_seqlens_int32,
        )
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
            return state.run(
                current_runtime,
                kv_cache=current_fixture.kv_cache,
                attention_sink=current_fixture.attention_sink,
            )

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

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(
            scratch=layout.scratch_specs()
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
    invocation: FrozenMapping = FrozenMapping(),
    override: SparseMlaConfig | None = None,
) -> Plan:
    """Declare the exact GLM_NEXT paged cache-writer specialization."""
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
    attention_sink=None,
):
    """Run the resident launchers held by a published plan."""
    prepared_state = state(plan, device=binding.q.device)
    return prepared_state.run(
        binding,
        kv_cache=binding.kv_cache if kv_cache is None else kv_cache,
        attention_sink=attention_sink,
    )


def writer_state(plan, *, device=None) -> _WriterState:
    return require_prepared(plan, TUNING.component_id, device)


__all__ = [
    "bind",
    "compile_sparse_mla",
    "plan",
    "plan_cache_writer",
    "run",
    "state",
    "writer_state",
]
