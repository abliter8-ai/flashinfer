"""Host validation for immutable history snapshots and prepared writer identities."""

from dataclasses import replace

import pytest
import torch

from b12x.attention.compressed_sparse_mla.cache_writer import (
    CacheWriterQuery,
    TUNING,
    _validate_query,
)
from b12x.attention._shared.mla import kv_cache as writer


def snapshot_query(**changes):
    return replace(
        CacheWriterQuery(
            max_rows=8,
            page_size=136,
            cache_kind="swa",
            snapshot_tokens=128,
            max_requests=1,
        ),
        **changes,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"snapshot_tokens": 64},
        {"max_requests": 0},
        {"page_size": 128},
        {"cache_format": "deepseek_v4"},
        {"cache_kind": "indexed"},
        {"snapshot_tokens": 0},
        {"snapshot_tokens": True},
        {"max_requests": 2**31},
    ],
)
def test_snapshot_query_rejects_incompatible_contracts(changes):
    with pytest.raises((TypeError, ValueError)):
        _validate_query(snapshot_query(**changes), None)


def test_snapshot_query_records_geometry_and_preserves_plain_writer_defaults():
    plain = CacheWriterQuery(max_rows=8, page_size=136, cache_kind="swa")
    snapshot = snapshot_query()
    for query in (plain, snapshot):
        _validate_query(query, None)
        encoded = TUNING.encode_query(query)
        assert set(encoded) == TUNING.query_fields
    assert TUNING.encode_query(plain) != TUNING.encode_query(snapshot)
    assert (plain.snapshot_tokens, plain.max_requests) == (0, 0)
    assert TUNING.query_schema_version == 24


def operands():
    history = torch.zeros((5, 128 * 528 + 256), dtype=torch.uint8)[:, : 128 * 528]
    cache = torch.empty((2, 136 * 528 + 32), dtype=torch.uint8)[:, : 136 * 528]
    rows = torch.tensor([4, 0], dtype=torch.int64)
    kv = torch.empty((8, 512), dtype=torch.bfloat16)
    slots = torch.empty(8, dtype=torch.int64)
    return history, rows, kv, cache, slots


@pytest.mark.parametrize("row_stride", [256, 512, 1024])
def test_empty_tensor_has_no_byte_span(row_stride):
    kv = torch.empty_strided((0, 512), (row_stride, 1), dtype=torch.bfloat16)
    assert writer._tensor_byte_span(kv) is None


def test_snapshot_meta_tensors_have_no_byte_span():
    with torch.device("meta"):
        args = operands()
    assert all(writer._tensor_byte_span(value) is None for value in args)
    writer._validate_cache_snapshot(*args, snapshot_tokens=128, max_requests=2)


def test_snapshot_checks_signed_byte_bounds_of_live_kv_rows():
    # PyTorch does not construct negative-stride views. The second logical
    # row lies one row pitch before the view's data pointer.
    class ReversedRows(torch.Tensor):
        def stride(self, dim=None):
            strides = (-1024, 1)
            return strides if dim is None else strides[dim]

    history, rows, _, cache, slots = operands()
    backing = torch.empty(cache.nbytes + 4096, dtype=torch.uint8)
    cache = backing[: cache.nbytes].view_as(cache)
    kv = backing[cache.nbytes :].view(torch.bfloat16).view(2, 1024)[:, :512]
    kv = kv.as_subclass(ReversedRows)
    assert writer._tensor_byte_span(kv) == (kv.data_ptr() - 2048, kv.data_ptr() + 1024)
    writer._validate_cache_snapshot(
        history, rows, kv, cache, slots[:1], snapshot_tokens=128, max_requests=2
    )
    with pytest.raises(ValueError, match="must not overlap"):
        writer._validate_cache_snapshot(
            history, rows, kv, cache, slots[:2], snapshot_tokens=128, max_requests=2
        )


@pytest.mark.parametrize("inside", [False, True], ids=["adjacent", "inside"])
def test_snapshot_accepts_empty_kv_and_slots_in_shared_storage(inside):
    history, rows, _, cache, _ = operands()
    backing = torch.empty(cache.nbytes + 1024, dtype=torch.uint8)
    cache = backing[: cache.nbytes].view_as(cache)
    start = 16 if inside else cache.nbytes
    kv = backing[start : start + 1024].view(torch.bfloat16).view(1, 512)
    slots = backing[start : start + 8].view(torch.int64)
    assert writer._tensor_byte_span(slots[:0]) is None
    writer._validate_cache_snapshot(
        history, rows, kv[:0], cache, slots[:0], snapshot_tokens=128, max_requests=2
    )
    writer._validate_cache_snapshot(
        history, rows, kv, cache, slots[:0], snapshot_tokens=128, max_requests=2
    )


@pytest.mark.parametrize("operand", ["history_rows", "slots"])
def test_snapshot_rejects_index_aliases_even_in_page_padding(operand):
    history, rows, kv, cache, slots = operands()
    padding = cache.as_strided((16,), (1,), storage_offset=cache.shape[1]).view(
        torch.int64
    )
    if operand == "history_rows":
        rows = padding
    else:
        slots = padding
    with pytest.raises(ValueError, match="must not overlap"):
        writer._validate_cache_snapshot(
            history, rows, kv, cache, slots, snapshot_tokens=128, max_requests=2
        )


def test_snapshot_layout_accepts_padded_source_and_destination_rows():
    args = operands()
    writer._validate_cache_snapshot(*args, snapshot_tokens=128, max_requests=2)


@pytest.mark.parametrize(
    "defect", ["rows_dtype", "rows_stride", "page_count", "history_width", "alias"]
)
def test_snapshot_layout_rejects_unsupported_views_and_read_write_aliases(defect):
    history, rows, kv, cache, slots = operands()
    if defect == "rows_dtype":
        rows = rows.int()
    elif defect == "rows_stride":
        rows = torch.zeros(4, dtype=torch.int64)[::2]
    elif defect == "page_count":
        cache = cache[:1]
    elif defect == "history_width":
        history = history[:, :-1]
    else:
        history = cache[:, : 128 * 528]
    with pytest.raises(ValueError):
        writer._validate_cache_snapshot(
            history, rows, kv, cache, slots, snapshot_tokens=128, max_requests=2
        )


def test_snapshot_program_identity_ignores_layer_offsets_and_runtime_row_strides(
    monkeypatch,
):
    # Only construct program facts; CUDA tensor bindings and compilation are not exercised.
    monkeypatch.setattr(writer, "_snapshot_cache_writer_args", lambda *args: ())
    history, rows, kv, cache, slots = operands()
    first = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )[2]
    backing = torch.empty((9, 128 * 528 + 512), dtype=torch.uint8)
    shifted = backing[:, 256 : 256 + 128 * 528]
    wider_cache = torch.empty((2, 136 * 528 + 64), dtype=torch.uint8)[:, : 136 * 528]
    strided_kv = torch.empty((8, 520), dtype=torch.bfloat16)[:, :512]
    second = writer._snapshot_cache_writer_launch(
        strided_kv, wider_cache, slots, shifted, rows, 136, 128
    )[2]
    assert first.hash_key == second.hash_key
    changed = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 135, 128
    )[2]
    assert first.hash_key != changed.hash_key


def test_snapshot_append_waits_on_pdl_before_global_stores():
    import inspect

    src = inspect.getsource(writer.SnapshotAndCacheDsv41SwaKernel.snapshot_append)
    wait_pos = src.find("griddepcontrol_wait()")
    copy_branch_pos = src.find("if task < copies:")
    first_store_pos = src.find("st_global_v4_u32")
    assert wait_pos != -1, "snapshot_append must guard PDL with griddepcontrol_wait()"
    assert copy_branch_pos != -1 and first_store_pos != -1
    assert wait_pos < copy_branch_pos < first_store_pos, (
        "griddepcontrol_wait() must precede the history-copy branch and all global stores "
        "so destination cache aliasing a preceding PDL producer's dead workspace cannot race"
    )


def test_cache_writer_pdl_gating_and_compile_spec_keys(monkeypatch):
    from b12x._lib.utils import pdl as pdl_mod
    from b12x.attention.compressed_sparse_mla import cache_writer as cw_mod

    monkeypatch.setattr(writer, "_snapshot_cache_writer_args", lambda *args: ())
    monkeypatch.setattr(writer, "_compressed_cache_writer_args", lambda *args: ())
    monkeypatch.setattr(writer, "_to_kernel_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(writer, "current_cuda_stream", lambda: None)

    # Default constructors do not hardcode use_pdl=True.
    assert writer.ConcatAndCacheGlmNextMlaKernel(64).use_pdl is False
    assert writer.SnapshotAndCacheDsv41SwaKernel(136, 128).use_pdl is False

    # CPU tensors always resolve use_pdl=False.
    history, rows, kv, cache, slots = operands()
    k_snap_cpu, _, spec_snap_cpu = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )
    assert k_snap_cpu.use_pdl is False
    assert spec_snap_cpu.version == 6

    # Mock SM120 device capability so we can test PDL ON vs OFF on CPU CI.
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    real_cache_writer_pdl = writer._cache_writer_pdl_enabled
    monkeypatch.setattr(
        writer,
        "_cache_writer_pdl_enabled",
        lambda _dev, *, num_tokens=None: real_cache_writer_pdl(
            "cuda:0", num_tokens=num_tokens
        ),
    )

    # 1. Snapshot writer: PDL toggle flips kernel.use_pdl and KernelCompileSpec hash_key.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    k_snap_on, _, spec_snap_on = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )
    k_comp_on, _, spec_comp_on = writer._compressed_cache_writer_launch(
        kv, cache, slots, 136, "swa", "deepseek_v41"
    )
    kv_3d = torch.empty((2, 64, 528), dtype=torch.uint8)
    k_glm_on, _, spec_glm_on = writer._glm_next_cache_writer_launch(kv, kv_3d, slots)
    assert k_snap_on.use_pdl is True
    assert k_comp_on.use_pdl is True
    assert k_glm_on.use_pdl is True
    assert spec_glm_on.version == 2
    assert spec_comp_on.version == 4

    # 1b. Large prefill grids (> 256 tokens) disable consumer PDL even on SM120.
    kv_prefill = torch.empty((257, 512), dtype=torch.bfloat16)
    slots_prefill = torch.arange(257, dtype=torch.int64)
    k_comp_prefill, _, _ = writer._compressed_cache_writer_launch(
        kv_prefill, cache, slots_prefill, 136, "swa", "deepseek_v41"
    )
    k_glm_prefill, _, _ = writer._glm_next_cache_writer_launch(
        kv_prefill, kv_3d, slots_prefill
    )
    assert k_comp_prefill.use_pdl is False
    assert k_glm_prefill.use_pdl is False

    # Decode boundary (256 tokens) keeps PDL enabled.
    kv_decode_edge = torch.empty((256, 512), dtype=torch.bfloat16)
    slots_decode_edge = torch.arange(256, dtype=torch.int64)
    k_comp_edge, _, _ = writer._compressed_cache_writer_launch(
        kv_decode_edge, cache, slots_decode_edge, 136, "swa", "deepseek_v41"
    )
    k_glm_edge, _, _ = writer._glm_next_cache_writer_launch(
        kv_decode_edge, kv_3d, slots_decode_edge
    )
    assert k_comp_edge.use_pdl is True
    assert k_glm_edge.use_pdl is True

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    k_snap_off, _, spec_snap_off = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )
    k_comp_off, _, spec_comp_off = writer._compressed_cache_writer_launch(
        kv, cache, slots, 136, "swa", "deepseek_v41"
    )
    k_glm_off, _, spec_glm_off = writer._glm_next_cache_writer_launch(kv, kv_3d, slots)
    assert k_snap_off.use_pdl is False
    assert k_comp_off.use_pdl is False
    assert k_glm_off.use_pdl is False
    assert spec_snap_on.hash_key != spec_snap_off.hash_key
    assert spec_comp_on.hash_key != spec_comp_off.hash_key
    assert spec_glm_on.hash_key != spec_glm_off.hash_key

    # 2. compile_cache_writer context_key distinguishes PDL state for decode vs prefill.
    q_snap = snapshot_query().to_dict()
    q_prefill = {**q_snap, "max_rows": 9216}
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    key_on = cw_mod._cache_writer_pdl_key(q_snap, 0)
    key_prefill = cw_mod._cache_writer_pdl_key(q_prefill, 0)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    key_off = cw_mod._cache_writer_pdl_key(q_snap, 0)
    assert key_on == (True,)
    assert key_prefill == (False,)
    # 2b. Flat GLM_NEXT cache-writer signature stays constant across <=256 and >256 tokens
    # (preventing CUDA-graph capture misses), while prepared max_tokens gates PDL on capacity.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    sig_flat_dec = writer._glm_next_cache_writer_signature(
        kv, kv_3d, slots, max_tokens=None
    )
    sig_flat_pre = writer._glm_next_cache_writer_signature(
        kv_prefill, kv_3d, slots_prefill, max_tokens=None
    )
    assert sig_flat_dec == sig_flat_pre
    assert sig_flat_dec[3] is True
    sig_prep_dec = writer._glm_next_cache_writer_signature(
        kv, kv_3d, slots, max_tokens=4
    )
    sig_prep_pre = writer._glm_next_cache_writer_signature(
        kv_prefill, kv_3d, slots_prefill, max_tokens=257
    )
    assert sig_prep_dec[3] is True
    assert sig_prep_pre[3] is False


def test_h24_latent_scale_gating_and_mxfp8_inv_rope_query_validation():
    import inspect

    from b12x.attention._shared.mla import h24_decode, h24_prefill
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat
    from b12x.attention.compressed_sparse_mla._tuning import (
        SparseMlaQuery,
        _validate_query as validate_mla_query,
    )

    # 1. H24 decode/prefill reject latent_scale != 1.0 in eligibility & launchers.
    fake_q = torch.empty((4, 24, 512), dtype=torch.bfloat16)
    assert (
        h24_decode.is_h24_decode_eligible(
            q_all=fake_q,
            model_type=int(ModelType.DSV41),
            compute_mode=int(ComputeMode.BF16),
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            fp8_rope=False,
            per_token_len=True,
            latent_scale_per_token=False,
            v41_fp8_internal=False,
            topk=64,
            has_extra=False,
            extra_topk=0,
            latent_scale=0.5,
        )
        is False
    )
    assert (
        h24_prefill.is_h24_prefill_eligible(
            q=fake_q,
            model_type=int(ModelType.DSV41),
            compute_mode=int(ComputeMode.BF16),
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            fp8_rope=False,
            latent_scale_per_token=False,
            fp8_internal=False,
            latent_scale=0.5,
        )
        is False
    )
    dummy = torch.empty((4,), dtype=torch.int32)
    with pytest.raises(ValueError, match="latent_scale == 1.0"):
        h24_decode.launch_h24_decode(
            fake_q,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            1.0,
            0.5,
            64,
            64,
            0,
            1,
            1,
            1,
            528,
            1,
            0,
            None,
            0,
            has_extra=False,
        )
    with pytest.raises(ValueError, match="latent_scale == 1.0"):
        h24_prefill.launch_h24_prefill(
            fake_q,
            dummy,
            dummy,
            dummy,
            dummy,
            fake_q,
            dummy,
            dummy,
            dummy,
            dummy,
            1.0,
            0.5,
            64,
            64,
            1,
            528,
            False,
            False,
            0,
            1,
            1,
            0,
        )

    # 2. SparseMlaQuery validates mxfp8_inv_rope_heads_per_group.
    base_q = SparseMlaQuery(
        cache_format="deepseek_v41",
        layout="compressed_dsv4",
        mode="extend",
        q_dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=24,
        qk_head_dim=512,
        v_head_dim=512,
        swa_width=128,
        swa_page_size=64,
        indexed_width=256,
        indexed_page_size=64,
        query_rows=32,
        max_batch=32,
        max_kv_rows=0,
        max_page_table_width=384,
        max_q_chunks=None,
        decode_row_capacity=None,
        use_cuda_graph=False,
        q_shape=(32, 24, 512),
        q_stride=(24 * 512, 512, 1),
        q_alignment=16,
        swa_cache_shape=(8, 64 * 528),
        swa_cache_stride=(64 * 528, 1),
        swa_cache_alignment=16,
        indexed_cache_present=True,
        indexed_cache_shape=(8, 64 * 288),
        indexed_cache_stride=(64 * 288, 1),
        indexed_cache_alignment=16,
        attn_sink_present=True,
        return_lse=False,
        lse_scale="base2",
        output_mode="provided",
        mxfp8_inv_rope_heads_per_group=8,
    )
    validate_mla_query(base_q, None)
    for bad_changes in (
        {"mxfp8_inv_rope_heads_per_group": -1},
        {"mxfp8_inv_rope_heads_per_group": True},
        {"mxfp8_inv_rope_heads_per_group": 5},  # does not divide 24
        {"mode": "decode"},
        {"cache_format": "deepseek_v4"},
        {
            "fused_mxfp8_wo": True,
            "output_mode": "mxfp8_wo",
            "mxfp8_heads_per_group": 8,
            "mxfp8_positions_dtype": "int64",
            "mxfp8_cos_sin_dtype": "bfloat16",
            "mxfp8_cos_sin_stride": 64,
        },
    ):
        with pytest.raises((TypeError, ValueError)):
            validate_mla_query(replace(base_q, **bad_changes), None)

    # 3. Structural contract checks for Blocker #1 (disjoint SMEM is_last) and Blocker #2 (coherent loads under PDL).
    split_src = inspect.getsource(h24_prefill.H24PrefillSplitKernel._split_kernel_body)
    assert "reduce_addr + Int32(16)" in split_src
    assert "_split_arrive_elect_last" in split_src
    assert "coherent_loads=self.use_pdl" in split_src
    s0_src = inspect.getsource(h24_decode.s0_load_q24)
    assert "coherent_loads" in s0_src and "ld_global_v4_u32" in s0_src
    s7_src = inspect.getsource(h24_prefill._s7_epilogue_mxfp8_inv_rope_h24)
    assert "coherent_loads" in s7_src and "ld_global_u32" in s7_src
    merge_src = inspect.getsource(h24_prefill._fused_register_direct_sink_merge_prefill)
    assert "coherent_loads" in merge_src and "ld_global_u32" in merge_src


def test_compressed_api_mxfp8_inv_rope_empty_rows_and_decode_validation(
    monkeypatch,
) -> None:
    """Verify rows==0 fused MXFP8 return, pair/mutual-exclusion checks, and decode rejection."""
    from types import SimpleNamespace

    from b12x.attention._shared.mla import compressed_api

    monkeypatch.setattr(compressed_api, "_use_sm120_sparse_mla", lambda **kwargs: True)
    page_size = 64
    swa_cache = torch.zeros((1, page_size * 528), dtype=torch.uint8)
    mxfp8_vals = torch.empty((0, 3, 4096), dtype=torch.float8_e4m3fn)
    mxfp8_scales = torch.empty((0,), dtype=torch.uint8)

    def _make_binding(rows: int, mode: str):
        scratch = SimpleNamespace(
            cache_format="deepseek_v41",
            mode=mode,
            max_total_q=32,
            max_batch=32,
            num_q_heads=24,
            head_dim=512,
            v_head_dim=512,
            topk=128,
            output_buffer=None,
            final_lse=torch.zeros((32, 24), dtype=torch.float32),
            execution_config=SimpleNamespace(
                v41_compute_mode="bf16",
                v41_heads_per_block=16,
                swa32_pipe=False,
            ),
        )
        return SimpleNamespace(
            scratch=scratch,
            q=torch.zeros((rows, 24, 512), dtype=torch.bfloat16),
            swa_indices=torch.zeros((rows, 64), dtype=torch.int32),
            swa_lengths=torch.zeros((rows,), dtype=torch.int32),
            indexed_indices=None,
            indexed_lengths=None,
            indexed_page_table=None,
            indexed_request_ids=None,
            q_angles=None,
        )

    # 1. rows == 0 with scratch.output_buffer=None returns (vals, scales[, lse]) cleanly.
    b0 = _make_binding(0, "extend")
    res_no_lse = compressed_api.compressed_sparse_mla_decode_forward(
        binding=b0,
        swa_k_cache=swa_cache,
        sm_scale=1.0,
        swa_page_size=page_size,
        prepared=("fake_prefill",),
        out_mxfp8_values=mxfp8_vals,
        out_mxfp8_scale_mma=mxfp8_scales,
        return_lse=False,
    )
    assert res_no_lse == (mxfp8_vals, mxfp8_scales)

    res_with_lse = compressed_api.compressed_sparse_mla_decode_forward(
        binding=b0,
        swa_k_cache=swa_cache,
        sm_scale=1.0,
        swa_page_size=page_size,
        prepared=("fake_prefill",),
        out_mxfp8_values=mxfp8_vals,
        out_mxfp8_scale_mma=mxfp8_scales,
        return_lse=True,
    )
    assert len(res_with_lse) == 3
    assert res_with_lse[0] is mxfp8_vals and res_with_lse[1] is mxfp8_scales
    assert tuple(res_with_lse[2].shape) == (0, 24)

    # 2. Partial pair rejected up front (even when rows == 0).
    with pytest.raises(ValueError, match="provided together"):
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=b0,
            swa_k_cache=swa_cache,
            sm_scale=1.0,
            swa_page_size=page_size,
            prepared=("fake_prefill",),
            out_mxfp8_values=mxfp8_vals,
        )
    with pytest.raises(ValueError, match="provided together"):
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=b0,
            swa_k_cache=swa_cache,
            sm_scale=1.0,
            swa_page_size=page_size,
            prepared=("fake_prefill",),
            out_mxfp8_scale_mma=mxfp8_scales,
        )

    # 3. Mutually exclusive with out and mxfp8_wo_out.
    with pytest.raises(ValueError, match="mutually exclusive"):
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=b0,
            swa_k_cache=swa_cache,
            sm_scale=1.0,
            swa_page_size=page_size,
            prepared=("fake_prefill",),
            out=torch.empty((0, 24, 512), dtype=torch.bfloat16),
            out_mxfp8_values=mxfp8_vals,
            out_mxfp8_scale_mma=mxfp8_scales,
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=b0,
            swa_k_cache=swa_cache,
            sm_scale=1.0,
            swa_page_size=page_size,
            prepared=("fake_prefill",),
            mxfp8_wo_out=object(),
            out_mxfp8_values=mxfp8_vals,
            out_mxfp8_scale_mma=mxfp8_scales,
        )

    # 4. Decode route rejects out_mxfp8_values/out_mxfp8_scale_mma instead of silently dropping.
    b1_dec = _make_binding(1, "decode")
    with pytest.raises(ValueError, match="single-pass prefill route"):
        compressed_api.compressed_sparse_mla_decode_forward(
            binding=b1_dec,
            swa_k_cache=swa_cache,
            sm_scale=1.0,
            swa_page_size=page_size,
            prepared=object(),
            out_mxfp8_values=torch.empty((1, 3, 4096), dtype=torch.float8_e4m3fn),
            out_mxfp8_scale_mma=torch.empty((1,), dtype=torch.uint8),
        )


def test_h24_prefill_stride_guard_and_merge_output_dim_and_prepared_fastpath(
    monkeypatch,
) -> None:
    """Verify H24PrefillKernel output_stride_row % 8 guard and merge.py output dim / prepared fast path."""
    import inspect

    from b12x.attention._shared.mla import h24_prefill, merge

    # 1. H24PrefillKernel guards output_stride_row % 8 == 0 in both empty-row and normal epilogue.
    prefill_src = inspect.getsource(h24_prefill.H24PrefillKernel)
    assert prefill_src.count("self.output_stride_row % 8 == 0") >= 2

    # 2. merge._launch_sparse_mla_split_decode_merge uses output.shape[2] (not contract_output.shape[2]).
    seen_dims: list[int] = []
    orig_select = merge._select_reg_direct_mode

    def _spy_select(m_rows, static_num_chunks, v_head_dim):
        seen_dims.append(v_head_dim)
        return orig_select(m_rows, static_num_chunks, v_head_dim)

    monkeypatch.setattr(merge, "_select_reg_direct_mode", _spy_select)
    monkeypatch.setattr(merge, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(merge, "_to_kernel_tensor", lambda t, *a, **k: t)
    monkeypatch.setattr(merge, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(merge, "b12x_launch", lambda *a, **k: "launched")
    monkeypatch.setattr(
        merge, "_build_sparse_mla_split_merge_kernel", lambda *a, **k: object()
    )

    tmp_out = torch.zeros((4, 24, 4, 512), dtype=torch.bfloat16)
    tmp_lse = torch.zeros((4, 24, 4), dtype=torch.float32)
    num_chunks_ptr = torch.full((1,), 4, dtype=torch.int32)
    narrow_out = torch.zeros((4, 24, 256), dtype=torch.bfloat16)
    wide_contract_out = torch.zeros((4, 24, 512), dtype=torch.bfloat16)
    sink = torch.zeros((24,), dtype=torch.float32)

    merge._sparse_mla_split_decode_merge_flat_launch(
        tmp_out,
        tmp_lse,
        num_chunks_ptr,
        narrow_out,
        sink,
        tmp_out,
        tmp_lse,
        wide_contract_out,
        4,
        False,
    )
    assert seen_dims == [256]

    # 3. _prepared is not None short-circuits before sm120_consumer_pdl_enabled and _select_reg_direct_mode.
    def _boom(*args, **kwargs):
        raise AssertionError("should not run on prepared merge replay")

    monkeypatch.setattr(merge, "sm120_consumer_pdl_enabled", _boom)
    monkeypatch.setattr(merge, "_select_reg_direct_mode", _boom)
    monkeypatch.setattr(merge, "run_compiled", lambda fn, args: (fn, len(args)))

    tag = object()
    assert merge._sparse_mla_split_decode_merge_flat_launch(
        tmp_out,
        tmp_lse,
        num_chunks_ptr,
        wide_contract_out,
        sink,
        tmp_out,
        tmp_lse,
        wide_contract_out,
        4,
        False,
        _prepared=tag,
    ) == (tag, 5)
    assert merge._sparse_mla_split_decode_merge_flat_launch(
        tmp_out,
        tmp_lse,
        num_chunks_ptr,
        wide_contract_out,
        sink,
        tmp_out,
        tmp_lse,
        wide_contract_out,
        4,
        True,
        _prepared=tag,
    ) == (tag, 6)


def test_prepared_unified_decode_validates_h24_q_rope_and_split_swa_metadata() -> None:
    """Verify prepared unified decode rejects mismatched q_angles / swa_history / swa_history_rows."""
    import inspect
    from types import SimpleNamespace

    from b12x.attention._shared.mla import (
        h24_decode,
        h24_prefill,
        kernel,
        kv_cache,
        prefill_mg,
    )
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )
    from b12x.attention.compressed_sparse_mla.cache_writer import _cache_writer_pdl_key

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    q = torch.zeros((4, 24, 512), dtype=torch.bfloat16)
    swa_cache = torch.zeros((1, 64 * 528), dtype=torch.uint8)
    swa_idx = torch.zeros((4, 64), dtype=torch.int32)
    swa_len = torch.full((4,), 64, dtype=torch.int32)
    ws = SimpleNamespace(
        max_chunks_per_row=4,
        num_chunks_value=4,
        tmp_output=torch.zeros((4, 24, 4, 512), dtype=torch.bfloat16),
        tmp_lse=torch.zeros((4, 24, 4), dtype=torch.float32),
        output_buffer=torch.zeros((4, 24, 512), dtype=torch.bfloat16),
        final_lse=torch.zeros((4, 24), dtype=torch.float32),
        num_chunks_ptr=torch.full((1,), 4, dtype=torch.int32),
    )

    def _make_prepared(*, h24_q_rope: bool, h24_split_swa: bool):
        return kernel.UnifiedDecodeLaunch(
            traits=traits,
            rows=4,
            heads=24,
            topk=64,
            extra_topk=0,
            swa_page_size=64,
            indexed_page_size=64,
            max_chunks=4,
            num_chunks=1,
            num_splits=1,
            chunks_per_split=1,
            native_dsv4_h8=False,
            native_dsv4_h16=False,
            native_glm_h8=False,
            native_dsv41_fp8=False,
            v41_heads_per_block=None,
            hpb=16,
            h_blocks=2,
            h_blocks_full=1,
            rem_heads=8,
            has_extra=False,
            has_attn_sink=False,
            return_lse=False,
            sm_count=188,
            vector_q=True,
            grid_programs=(object(),),
            merge_program=None,
            lse_program=None,
            direct_output=True,
            native_dsv41_h24=True,
            h24_fused_merge=False,
            h24_cw32=False,
            h24_cw32_main_chunks=0,
            h24_cw32_splits=0,
            h24_q_rope=h24_q_rope,
            h24_split_swa=h24_split_swa,
        )

    angles = torch.zeros((4, 64), dtype=torch.float32)
    hist = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    hist_rows = torch.zeros((4,), dtype=torch.int64)

    # Unexpected q_angles when h24_q_rope=False
    with pytest.raises(ValueError, match="prepared launch"):
        kernel.run_unified_decode(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            workspace=ws,
            sm_scale=1.0,
            swa_page_size=64,
            prepared=_make_prepared(h24_q_rope=False, h24_split_swa=False),
            q_angles=angles,
        )
    # Missing q_angles when h24_q_rope=True
    with pytest.raises(ValueError, match="prepared launch"):
        kernel.run_unified_decode(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            workspace=ws,
            sm_scale=1.0,
            swa_page_size=64,
            prepared=_make_prepared(h24_q_rope=True, h24_split_swa=False),
        )
    # Unexpected swa_history / swa_history_rows when h24_split_swa=False
    for extra in ({"swa_history": hist}, {"swa_history_rows": hist_rows}):
        with pytest.raises(ValueError, match="prepared launch"):
            kernel.run_unified_decode(
                q_all=q,
                swa_k_cache=swa_cache,
                swa_indices=swa_idx,
                swa_topk_lengths=swa_len,
                workspace=ws,
                sm_scale=1.0,
                swa_page_size=64,
                prepared=_make_prepared(h24_q_rope=False, h24_split_swa=False),
                **extra,
            )
    # Missing swa_history / swa_history_rows when h24_split_swa=True
    with pytest.raises(ValueError, match="prepared launch"):
        kernel.run_unified_decode(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=swa_idx,
            swa_topk_lengths=swa_len,
            workspace=ws,
            sm_scale=1.0,
            swa_page_size=64,
            prepared=_make_prepared(h24_q_rope=False, h24_split_swa=True),
        )

    # Structural verification of row-stride guards, explicit kv_ready_before_pdl gate,
    # u64 valid-mask bounds guard, and shared cache-writer PDL predicate.
    assert h24_prefill.KERNEL_VERSION == 3
    assert h24_decode.KERNEL_VERSION == 5
    body_src = inspect.getsource(h24_decode.H24DecodeKernel._kernel_body)
    assert body_src.count("cute.arch.barrier()") == 1
    assert body_src.index("cute.arch.barrier()") < body_src.index("defer_pdl_to_math")
    assert "self.kv_ready_before_pdl" in body_src
    assert body_src.index("if is_io:") < body_src.index(
        "if cutlass.const_expr(defer_pdl_to_math):\n                    cute.arch.griddepcontrol_wait()"
    )
    for fn in (
        h24_decode.H24DecodeKernel.__init__,
        h24_decode.launch_h24_decode,
        h24_decode.run_h24_decode,
    ):
        sig = inspect.signature(fn)
        assert "kv_ready_before_pdl" in sig.parameters
        assert sig.parameters["kv_ready_before_pdl"].default is False

    # Verify kv_ready_before_pdl is folded into KernelCompileSpec cache keys.
    from b12x._lib import compiler as b12x_compiler

    captured_specs = []

    def _capture_launch(_entry, *, compile_spec, compile_args, runtime_args):
        captured_specs.append(compile_spec)
        return compile_spec

    orig_launch = b12x_compiler.launch
    orig_runtime_args = h24_decode._decode_runtime_args
    b12x_compiler.launch = _capture_launch
    h24_decode._decode_runtime_args = lambda *a, **k: ()
    try:
        mid_out = torch.empty((4, 24, 1, 512), dtype=torch.bfloat16)
        mid_lse = torch.empty((4, 24, 1), dtype=torch.float32)
        for kv_ready in (False, True):
            h24_decode.launch_h24_decode(
                q,
                swa_cache.reshape(-1),
                swa_idx,
                mid_out,
                mid_lse,
                swa_len,
                swa_cache.reshape(-1),
                swa_idx,
                swa_len,
                1.0,
                1.0,
                64,
                64,
                0,
                1,
                1,
                1,
                64 * 528,
                1,
                0,
                None,
                0,
                has_extra=False,
                use_pdl=True,
                kv_ready_before_pdl=kv_ready,
                split_swa=(hist, hist_rows),
            )
    finally:
        b12x_compiler.launch = orig_launch
        h24_decode._decode_runtime_args = orig_runtime_args
    assert len(captured_specs) == 2
    assert captured_specs[0].hash_key != captured_specs[1].hash_key
    assert '["kv_ready_before_pdl",0]' in captured_specs[0].json_key
    assert '["kv_ready_before_pdl",1]' in captured_specs[1].json_key

    # Verify io_mg u64 valid-mask SMEM store is guarded against io_lane >= 64 OOB.
    from b12x.attention._shared.mla import io_mg

    io_mg_src = inspect.getsource(io_mg.io_issue_gather_glm_mg)
    assert "if io_lane < Int32(64) and (io_lane & Int32(31)) == Int32(0):" in io_mg_src
    assert (
        inspect.signature(io_mg.io_issue_gather_glm_mg)
        .parameters["valid_mask_dst_addr"]
        .default
        is None
    )
    assert "io_iters == 1" in io_mg_src
    split_src = inspect.getsource(h24_prefill.H24PrefillSplitKernel._split_kernel_body)
    assert split_src.count("self.output_stride_row % 8 == 0") >= 2
    assert split_src.count("self.mid_out_stride_row % 8 == 0") >= 2
    dec_src = inspect.getsource(h24_decode.H24DecodeKernel)
    assert dec_src.count("self.output_stride_row % 8 == 0") >= 2
    assert dec_src.count("self.mid_out_stride_row % 8 == 0") >= 1
    mg_src = inspect.getsource(prefill_mg.UnifiedPrefillMGKernel)
    assert mg_src.count("self.output_stride_row % 8 == 0") >= 3
    empty_mg_src = inspect.getsource(prefill_mg.s7_empty_row_zero_store_mg)
    assert "output_stride_row % 8 == 0" in empty_mg_src
    assert kv_cache.cache_writer_uses_pdl(cache_format="deepseek_v41", cache_kind="swa")
    assert kv_cache.cache_writer_uses_pdl(
        cache_format="deepseek_v41", cache_kind="indexed"
    )
    assert not kv_cache.cache_writer_uses_pdl(
        cache_format="deepseek_v4", cache_kind="indexed"
    )
    assert _cache_writer_pdl_key(
        {"cache_format": "deepseek_v4", "cache_kind": "indexed"}, 0
    ) == (False,)


def test_h24_normalize_mxfp8_outputs_strided_2d_and_validation() -> None:
    """_normalize_mxfp8_outputs returns zero-copy strided 2D view and validates stride/dtype/device/alignment."""
    import inspect

    from b12x.attention._shared.mla import h24_prefill
    from b12x.attention.compressed_sparse_mla import _scratch

    rows = 4
    group_width = 24 * 512
    row_stride = group_width + 64
    m_tiles = (rows + 127) // 128
    k_tiles = 24 * 4

    # Allocate with headroom so we can construct exact 16B-aligned and misaligned views on CPU.
    raw = torch.empty(rows * row_stride + 32, dtype=torch.uint8)
    align16_off = (-int(raw.data_ptr())) % 16
    aligned_2d = raw[align16_off : align16_off + rows * row_stride].view(
        rows, row_stride
    )
    strided_vals = aligned_2d.as_strided((rows, group_width), (row_stride, 1)).view(
        torch.float8_e4m3fn
    )

    sc_raw = torch.empty(1 * m_tiles * k_tiles * 32 * 4 * 4 + 8, dtype=torch.uint8)
    align4_off = (-int(sc_raw.data_ptr())) % 4
    sc_aligned = sc_raw[align4_off : align4_off + m_tiles * k_tiles * 32 * 4 * 4].view(
        1, m_tiles, k_tiles, 32, 4, 4
    )
    angles = torch.zeros((rows, 64), dtype=torch.float32)

    val_flat, sc_flat, inv_2d, hpg, mt, stride_t, stride_g = (
        h24_prefill._normalize_mxfp8_outputs(
            strided_vals,
            sc_aligned,
            angles,
            num_tokens=rows,
            device=torch.device("cpu"),
            mxfp8_heads_per_group=24,
        )
    )
    assert val_flat.data_ptr() == strided_vals.data_ptr()
    assert val_flat.numel() == (rows - 1) * row_stride + group_width
    assert sc_flat.data_ptr() == sc_aligned.data_ptr()
    assert inv_2d.shape == (rows, 64)
    assert (hpg, mt, stride_t, stride_g) == (24, m_tiles, row_stride, 0)

    # Stride < group_width rejected.
    bad_overlap = aligned_2d.as_strided(
        (rows, group_width), (group_width - 16, 1)
    ).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="row stride"):
        h24_prefill._normalize_mxfp8_outputs(
            bad_overlap, sc_aligned, angles, num_tokens=rows, device=torch.device("cpu")
        )

    # Non-16B-aligned row stride rejected.
    bad_stride = (
        raw[align16_off : align16_off + rows * (group_width + 8)]
        .as_strided((rows, group_width), (group_width + 8, 1))
        .view(torch.float8_e4m3fn)
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        h24_prefill._normalize_mxfp8_outputs(
            bad_stride, sc_aligned, angles, num_tokens=rows, device=torch.device("cpu")
        )

    # Wrong dtypes rejected.
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        h24_prefill._normalize_mxfp8_outputs(
            torch.empty((rows, group_width), dtype=torch.bfloat16),
            sc_aligned,
            angles,
            num_tokens=rows,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="float8_e8m0fnu or uint8"):
        h24_prefill._normalize_mxfp8_outputs(
            strided_vals,
            torch.empty((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.float32),
            angles,
            num_tokens=rows,
            device=torch.device("cpu"),
        )

    # Misaligned base pointers rejected.
    misaligned_vals = (
        raw[align16_off + 1 : align16_off + 1 + rows * group_width]
        .view(rows, group_width)
        .view(torch.float8_e4m3fn)
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        h24_prefill._normalize_mxfp8_outputs(
            misaligned_vals,
            sc_aligned,
            angles,
            num_tokens=rows,
            device=torch.device("cpu"),
        )
    misaligned_sc = sc_raw[
        align4_off + 1 : align4_off + 1 + m_tiles * k_tiles * 32 * 4 * 4
    ].view(1, m_tiles, k_tiles, 32, 4, 4)
    with pytest.raises(ValueError, match="4-byte aligned"):
        h24_prefill._normalize_mxfp8_outputs(
            strided_vals,
            misaligned_sc,
            angles,
            num_tokens=rows,
            device=torch.device("cpu"),
        )

    # Device mismatch rejected.
    with pytest.raises(ValueError, match="reside on q.device"):
        h24_prefill._normalize_mxfp8_outputs(
            strided_vals,
            sc_aligned,
            angles,
            num_tokens=rows,
            device=torch.device("meta"),
        )

    # Verify CPU scratch planning stays decoupled from CuTe-DSL H24 modules.
    scratch_src = inspect.getsource(_scratch._h24_prefill_splits)
    assert "import " not in scratch_src
    assert ".h24_decode" not in scratch_src and ".h24_prefill" not in scratch_src


def test_pcie_dma_copy_max_grid_and_mla_cache_writer_pdl_decode_gate() -> None:
    import inspect

    from b12x.attention._shared.mla import kv_cache
    from b12x.comm.pcie import _dma_kernels

    assert _dma_kernels.DMA_COPY_MAX_GRID == 128
    assert _dma_kernels._SM_COPY_MAX_GRID == 128
    assert kv_cache._CACHE_WRITER_PDL_MAX_TOKENS == 256
    assert "B12X_MLA_CACHE_WRITER_PDL" not in inspect.getsource(
        kv_cache._cache_writer_pdl_enabled
    )


def test_nvfp4_and_mla_compress_pdl_contracts(monkeypatch) -> None:
    """Verify Blocker 2/3 & mla_compress PDL keys, capture-constant flat NVFP4, and coherent-load gating."""
    import inspect

    from b12x._lib.utils import pdl as pdl_mod
    from b12x.attention.compressed_sparse_mla import rotary
    from b12x.attention.mla_compress import (
        _cute as mc_cute,
        _preparation as mc_prep,
    )
    from b12x.attention.sparse_mla import _preparation as sparse_prep

    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)

    # (a) sparse_mla._preparation nvfp4=True PDL context key across env=0/1 and <=256 vs >256.
    nvfp4_small = {"nvfp4": True, "slots_shape": (16,)}
    nvfp4_edge = {"nvfp4": True, "slots_shape": (256,)}
    nvfp4_large = {"nvfp4": True, "slots_shape": (257,)}
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert sparse_prep._glm_next_writer_pdl_key(nvfp4_small, 0) == (True,)
    assert sparse_prep._glm_next_writer_pdl_key(nvfp4_edge, 0) == (True,)
    assert sparse_prep._glm_next_writer_pdl_key(nvfp4_large, 0) == (False,)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert sparse_prep._glm_next_writer_pdl_key(nvfp4_small, 0) == (False,)
    assert sparse_prep._glm_next_writer_pdl_key(nvfp4_edge, 0) == (False,)

    # Verify compile_cache_writer & plan_cache_writer forward max_tokens and _WriterState.run avoids _launch.
    compile_src = inspect.getsource(sparse_prep.compile_cache_writer)
    plan_src = inspect.getsource(sparse_prep.plan_cache_writer)
    run_src = inspect.getsource(sparse_prep._WriterState.run)
    assert "max_tokens=int(slots.shape[0])" in compile_src
    assert "max_tokens=int(slot_mapping.shape[0])" in plan_src
    assert "_nvfp4_mla_writer_args" in run_src
    assert "_nvfp4_mla_writer_launch" not in run_src

    # (b) Flat NVFP4 writer signature & launch stay capture-constant across <=256 vs >256 tokens.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    real_cw_pdl = writer._cache_writer_pdl_enabled
    monkeypatch.setattr(
        writer,
        "_cache_writer_pdl_enabled",
        lambda _dev, *, num_tokens=None: real_cw_pdl("cuda:0", num_tokens=num_tokens),
    )
    kv_small = torch.empty((4, 512), dtype=torch.bfloat16)
    kpe_small = torch.empty((4, 64), dtype=torch.bfloat16)
    slots_small = torch.arange(4, dtype=torch.int64)
    kv_large = torch.empty((257, 512), dtype=torch.bfloat16)
    kpe_large = torch.empty((257, 64), dtype=torch.bfloat16)
    slots_large = torch.arange(257, dtype=torch.int64)
    kv_cache_368 = torch.empty((8, 64, 368), dtype=torch.uint8)
    kv_cache_304 = torch.empty((8, 64, 304), dtype=torch.uint8)

    for cache, per_tok, has_rope in (
        (kv_cache_368, False, True),
        (kv_cache_368, True, True),
        (kv_cache_304, True, False),
    ):
        sig_flat_dec = writer._nvfp4_mla_writer_signature(
            kv_small, cache, slots_small, per_tok, has_rope, max_tokens=None
        )
        sig_flat_pre = writer._nvfp4_mla_writer_signature(
            kv_large, cache, slots_large, per_tok, has_rope, max_tokens=None
        )
        assert sig_flat_dec == sig_flat_pre
        assert sig_flat_dec[6] is True
        sig_prep_dec = writer._nvfp4_mla_writer_signature(
            kv_small, cache, slots_small, per_tok, has_rope, max_tokens=4
        )
        sig_prep_pre = writer._nvfp4_mla_writer_signature(
            kv_large, cache, slots_large, per_tok, has_rope, max_tokens=257
        )
        assert sig_prep_dec[6] is True
        assert sig_prep_pre[6] is False

    # Warm flat launcher on 4 tokens, then replay during CUDA-graph capture on 257 tokens (no miss).
    capturing = [False]
    compiled_sentinel = object()
    compile_calls: list[int | None] = []
    launched: list[tuple[object, object]] = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(writer, "_nvfp4_mla_writer_args", lambda *a: ("args", len(a)))
    monkeypatch.setattr(
        writer, "run_compiled", lambda prog, args: launched.append((prog, args))
    )

    def _boom_launch(*_a, **_k):
        raise AssertionError(
            "flat launcher must use _nvfp4_mla_writer_args, not _launch"
        )

    monkeypatch.setattr(writer, "_nvfp4_mla_writer_launch", _boom_launch)

    def _fake_compile(*_a, max_tokens=None):
        compile_calls.append(max_tokens)
        sig = writer._nvfp4_mla_writer_signature(
            kv_small, kv_cache_368, slots_small, False, True, max_tokens=max_tokens
        )
        with writer._GLM_NEXT_WRITER_LOCK:
            writer._NVFP4_WRITER_COMPILED[sig] = compiled_sentinel
        return compiled_sentinel

    monkeypatch.setattr(writer, "_compile_nvfp4_mla_writer", _fake_compile)
    saved_cache = dict(writer._NVFP4_WRITER_COMPILED)
    writer._NVFP4_WRITER_COMPILED.clear()
    try:
        writer._concat_and_cache_nvfp4_mla_fp8_rope_flat_launch(
            kv_small, kpe_small, kv_cache_368, slots_small, False, True
        )
        assert compile_calls == [None]
        capturing[0] = True
        writer._concat_and_cache_nvfp4_mla_fp8_rope_flat_launch(
            kv_large, kpe_large, kv_cache_368, slots_large, False, True
        )
        assert compile_calls == [None]
        assert len(launched) == 2
        assert all(prog is compiled_sentinel for prog, _ in launched)
    finally:
        with writer._GLM_NEXT_WRITER_LOCK:
            writer._NVFP4_WRITER_COMPILED.clear()
            writer._NVFP4_WRITER_COMPILED.update(saved_cache)

    # (c) _mla_compress_pdl_key / _compress_pdl_key across <=256 vs >256 and env=0/1.
    def _mc_payload(max_tokens: int) -> dict[str, int]:
        return {
            "ratio": 2,
            "max_tokens": max_tokens,
            "max_requests": 4,
            "max_states": 8,
            "head_dim": 512,
        }

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert mc_prep._mla_compress_pdl_key(_mc_payload(16), 0) == (True,)
    assert mc_prep._mla_compress_pdl_key(_mc_payload(256), 0) == (True,)
    assert mc_prep._mla_compress_pdl_key(_mc_payload(257), 0) == (False,)
    assert mc_cute._compress_pdl_key(2, 16, 4, 8, 0) == (True,)
    assert mc_cute._compress_pdl_key(2, 256, 4, 8, 0) == (True,)
    assert mc_cute._compress_pdl_key(2, 257, 4, 8, 0) == (False,)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert mc_prep._mla_compress_pdl_key(_mc_payload(16), 0) == (False,)
    assert mc_prep._mla_compress_pdl_key(_mc_payload(256), 0) == (False,)
    assert mc_cute._compress_pdl_key(2, 16, 4, 8, 0) == (False,)
    assert mc_cute._compress_pdl_key(2, 256, 4, 8, 0) == (False,)

    # Structural check: no local has_side_effects=False _ld_global_u32 in kv_cache, and
    # coherent loads are gated on self.use_pdl in all three kernels.
    assert not hasattr(writer, "_ld_global_u32")
    kv_src = inspect.getsource(writer.ConcatAndCacheNvfp4MlaFp8RopeKernel.kernel)
    assert "_ld_global_v8_u32" in kv_src and "ld_global_v4_u32" in kv_src
    rot_src = inspect.getsource(rotary._Rotate.kernel)
    assert "ld_global_v4_u32" in rot_src and "ld_global_u32" in rot_src
    mc_k_src = inspect.getsource(mc_cute._Compress.kernel)
    mc_c_src = inspect.getsource(mc_cute._Compress.commit)
    assert "ld_global_v4_u32" in mc_k_src and "ld_global_v4_u32" in mc_c_src
