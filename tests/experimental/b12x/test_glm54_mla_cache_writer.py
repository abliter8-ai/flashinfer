from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.compiler import run_compiled
from b12x._lib.utils import pdl as pdl_mod
from b12x.attention import sparse_mla
from b12x.attention._shared.mla import kv_cache as writer
from b12x.attention._shared.mla.kv_cache import (
    ConcatAndCacheGlmNextMlaKernel,
    ConcatAndCacheGlmNsaMlaKernel,
    _GLM_NEXT_E4M3_MAX_RCP,
    _compile_glm_nsa_mla_cache_writer,
    _glm_nsa_cache_writer_args,
    _validate_glm_nsa_mla_cache_writer_args,
    clear_glm_next_mla_kv_cache_kernel_cache,
    clear_glm_nsa_mla_kv_cache_kernel_cache,
    concat_and_cache_glm_nsa_mla,
)
from b12x.attention._shared.mla.reference import unpack_mla_kv_cache_reference

from .conftest import require_b12x as require_sm120


_LATENT_DIM = 512
_ROPE_DIM = 64
_GROUP_SIZE = 128
_NUM_GROUPS = _LATENT_DIM // _GROUP_SIZE
_SCALE_OFFSET = _LATENT_DIM
_ROPE_OFFSET = 528
_RECORD_BYTES = 656
_GLM_NEXT_RECORD_BYTES = 528
_SENTINEL = 0xA5
_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FP8_E4M3_MIN = float(torch.finfo(torch.float8_e4m3fn).min)
_ALLOCATOR_COUNTERS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
    "num_alloc_retries",
    "num_ooms",
)


def _allocator_counters(device: torch.device) -> dict[str, int]:
    stats = torch.cuda.memory_stats(device)
    return {name: int(stats.get(name, 0)) for name in _ALLOCATOR_COUNTERS}


def _pack_glm_nsa_reference(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
) -> torch.Tensor:
    """Pack 656-byte GLM_NSA FP8 + BF16 RoPE records matching writer arithmetic."""
    num_tokens = int(kv_c.shape[0])
    blocks = kv_c.contiguous().float().reshape(num_tokens, _NUM_GROUPS, _GROUP_SIZE)
    amax = blocks.abs().amax(dim=-1)
    rcp_max = torch.tensor(
        _GLM_NEXT_E4M3_MAX_RCP,
        dtype=torch.float32,
        device=kv_c.device,
    )
    scales = torch.where(amax != 0.0, amax * rcp_max, torch.ones_like(amax))
    inv_scales = 1.0 / scales
    quant = (
        (blocks * inv_scales.unsqueeze(-1))
        .clamp(_FP8_E4M3_MIN, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    quant_bytes = quant.view(torch.uint8).reshape(num_tokens, _LATENT_DIM)
    scale_bytes = scales.contiguous().view(torch.uint8).reshape(num_tokens, 16)
    rope_bytes = k_pe.contiguous().view(torch.uint8).reshape(num_tokens, _ROPE_DIM * 2)
    return torch.cat((quant_bytes, scale_bytes, rope_bytes), dim=1).contiguous()


@pytest.fixture(scope="module", autouse=True)
def _isolate_glm_nsa_cache():
    clear_glm_next_mla_kv_cache_kernel_cache()
    yield
    clear_glm_next_mla_kv_cache_kernel_cache()


def _valid_cpu_glm_nsa_args() -> list[torch.Tensor]:
    page_size = 64
    page_stride = page_size * _RECORD_BYTES + 256
    backing = torch.empty((2, page_stride), dtype=torch.uint8)
    cache = torch.as_strided(
        backing,
        size=(2, page_size, _RECORD_BYTES),
        stride=(page_stride, _RECORD_BYTES, 1),
    )
    return [
        torch.empty((2, _LATENT_DIM), dtype=torch.bfloat16),
        torch.empty((2, _ROPE_DIM), dtype=torch.bfloat16),
        cache,
        torch.arange(2, dtype=torch.int64),
    ]


@pytest.mark.parametrize(
    ("case", "error", "match"),
    [
        ("kv_c_shape", ValueError, r"kv_c must be \(num_tokens, 512\)"),
        ("kv_c_dtype", TypeError, "kv_c must be BF16"),
        ("k_pe_shape", ValueError, r"k_pe must be \(num_tokens, 64\)"),
        ("k_pe_dtype", TypeError, "k_pe must be BF16"),
        ("cache_shape", ValueError, r"kv_cache must be \(num_pages, page_size, 656\)"),
        ("cache_dtype", TypeError, "kv_cache must be uint8"),
        ("zero_pages", ValueError, "num_pages and page_size must be positive"),
        ("zero_page_size", ValueError, "num_pages and page_size must be positive"),
        ("slot_dtype", TypeError, "1-D int32 or int64"),
        ("slot_non_contig", ValueError, "slot_mapping must be contiguous"),
        ("short_kv_c", ValueError, "kv_c must cover slot_mapping"),
        ("short_k_pe", ValueError, "k_pe must cover slot_mapping"),
        ("kv_c_inner", ValueError, "kv_c rows must be innermost-contiguous"),
        ("kv_c_align", ValueError, "kv_c rows must be 4-byte aligned"),
        ("k_pe_inner", ValueError, "k_pe rows must be innermost-contiguous"),
        ("k_pe_align", ValueError, "k_pe rows must be 4-byte aligned"),
        ("record_stride", ValueError, "packed semantic records"),
        ("overlapping_pages", ValueError, "page stride must cover"),
        ("page_align", ValueError, "16-byte aligned"),
        ("cpu_device", ValueError, "all tensors must be on CUDA"),
    ],
)
def test_glm_nsa_cache_writer_rejects_invalid_contracts(
    case: str,
    error: type[Exception],
    match: str,
) -> None:
    kv_c, k_pe, cache, slots = _valid_cpu_glm_nsa_args()
    if case == "kv_c_shape":
        kv_c = torch.empty((2, _LATENT_DIM - 1), dtype=torch.bfloat16)
    elif case == "kv_c_dtype":
        kv_c = kv_c.float()
    elif case == "k_pe_shape":
        k_pe = torch.empty((2, _ROPE_DIM - 1), dtype=torch.bfloat16)
    elif case == "k_pe_dtype":
        k_pe = k_pe.to(torch.float16)
    elif case == "cache_shape":
        cache = torch.empty((2, 64, _GLM_NEXT_RECORD_BYTES), dtype=torch.uint8)
    elif case == "cache_dtype":
        cache = torch.empty((2, 64, _RECORD_BYTES), dtype=torch.bfloat16)
    elif case == "zero_pages":
        cache = torch.empty((0, 64, _RECORD_BYTES), dtype=torch.uint8)
    elif case == "zero_page_size":
        cache = torch.empty((2, 0, _RECORD_BYTES), dtype=torch.uint8)
    elif case == "slot_dtype":
        slots = slots.to(torch.int16)
    elif case == "slot_non_contig":
        slots = torch.arange(4, dtype=torch.int64)[::2]
    elif case == "short_kv_c":
        kv_c = kv_c[:1]
    elif case == "short_k_pe":
        k_pe = k_pe[:1]
    elif case == "kv_c_inner":
        kv_c = torch.empty((2, 2 * _LATENT_DIM), dtype=torch.bfloat16)[:, ::2]
    elif case == "kv_c_align":
        kv_c = torch.empty((2, _LATENT_DIM + 1), dtype=torch.bfloat16)[:, :_LATENT_DIM]
    elif case == "k_pe_inner":
        k_pe = torch.empty((2, 2 * _ROPE_DIM), dtype=torch.bfloat16)[:, ::2]
    elif case == "k_pe_align":
        k_pe = torch.empty((2, _ROPE_DIM + 1), dtype=torch.bfloat16)[:, :_ROPE_DIM]
    elif case == "record_stride":
        storage = torch.empty((2, 64, _RECORD_BYTES + 16), dtype=torch.uint8)
        cache = torch.as_strided(
            storage,
            size=(2, 64, _RECORD_BYTES),
            stride=(64 * (_RECORD_BYTES + 16), _RECORD_BYTES + 16, 1),
        )
    elif case == "overlapping_pages":
        semantic_page_bytes = 64 * _RECORD_BYTES
        storage = torch.empty(2 * semantic_page_bytes, dtype=torch.uint8)
        cache = torch.as_strided(
            storage,
            size=(2, 64, _RECORD_BYTES),
            stride=(semantic_page_bytes - 16, _RECORD_BYTES, 1),
        )
    elif case == "page_align":
        semantic_page_bytes = 64 * _RECORD_BYTES
        storage = torch.empty((2, semantic_page_bytes + 8), dtype=torch.uint8)
        cache = torch.as_strided(
            storage,
            size=(2, 64, _RECORD_BYTES),
            stride=(semantic_page_bytes + 8, _RECORD_BYTES, 1),
        )
    elif case != "cpu_device":
        raise AssertionError(f"unknown case {case}")

    with pytest.raises(error, match=match):
        _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, cache, slots)


@pytest.mark.parametrize("on_cuda", [False, True], ids=["cpu", "sm120"])
@torch.inference_mode()
def test_glm_nsa_cache_writer_rejects_aliases_before_launch(on_cuda: bool) -> None:
    device = require_sm120() if on_cuda else torch.device("cpu")
    cache = torch.full(
        (1, 64, _RECORD_BYTES), _SENTINEL, dtype=torch.uint8, device=device
    )
    kv_c = torch.ones((1, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    k_pe = torch.ones((1, _ROPE_DIM), dtype=torch.bfloat16, device=device)
    slots = torch.zeros(1, dtype=torch.int32, device=device)
    aliased_slots = cache[0, 0, 528:532].view(torch.int32)
    aliased_slots.zero_()
    aliased_kv = cache.view(-1)[: kv_c.nbytes].view(torch.bfloat16).view_as(kv_c)
    aliased_pe = cache[0, 0, _ROPE_OFFSET:].view(torch.bfloat16).view_as(k_pe)
    before = cache.clone()
    for latent, rope, mapping in (
        (kv_c, k_pe, aliased_slots),
        (aliased_kv, k_pe, slots),
        (kv_c, aliased_pe, slots),
    ):
        with pytest.raises(ValueError, match="must not overlap"):
            concat_and_cache_glm_nsa_mla(latent, rope, cache, mapping)
        assert torch.equal(cache, before)


@pytest.mark.parametrize("on_cuda", [False, True], ids=["cpu", "sm120"])
@torch.inference_mode()
def test_glm_nsa_cache_writer_preserves_page_tail_operands(on_cuda: bool) -> None:
    device = require_sm120() if on_cuda else torch.device("cpu")
    payload = 64 * _RECORD_BYTES
    backing = torch.full(
        (2, payload + 16 + 2 * _LATENT_DIM), _SENTINEL, dtype=torch.uint8, device=device
    )
    cache = backing[:, :payload].view(2, 64, _RECORD_BYTES)
    slots = backing[0, payload : payload + 8].view(torch.int32)
    slots[0], slots[1] = 0, 64
    kv_c = backing[:, payload + 16 :].view(torch.bfloat16)
    kv_c[0].fill_(0.5)
    kv_c[1].fill_(-1.0)
    k_pe = torch.arange(2 * _ROPE_DIM, dtype=torch.bfloat16, device=device).view(2, -1)
    if not on_cuda:
        with pytest.raises(ValueError, match="all tensors must be on CUDA"):
            _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, cache, slots)
        return

    expected = backing.clone()
    expected[:, :_RECORD_BYTES] = _pack_glm_nsa_reference(kv_c, k_pe)
    concat_and_cache_glm_nsa_mla(kv_c, k_pe, cache, slots)
    assert torch.equal(backing, expected)


@pytest.mark.parametrize("operand", ["kv_c", "k_pe"])
def test_glm_nsa_cache_writer_rejects_reversed_rows_inside_cache(operand: str) -> None:
    # PyTorch cannot construct a negative-stride view. Expose its metadata
    # with row zero just past the cache and row one inside the last page.
    class ReversedRows(torch.Tensor):
        def stride(self, dim=None):
            strides = (-self.shape[1], 1)
            return strides if dim is None else strides[dim]

    payload = 64 * _RECORD_BYTES
    backing = torch.empty(payload + 2048, dtype=torch.uint8)
    cache = backing[:payload].view(1, 64, _RECORD_BYTES)
    tail = backing[payload:].view(torch.bfloat16)
    kv_c = tail.view(2, _LATENT_DIM)
    k_pe = tail[: 2 * _ROPE_DIM].view(2, _ROPE_DIM)
    if operand == "kv_c":
        kv_c = kv_c.as_subclass(ReversedRows)
    else:
        k_pe = k_pe.as_subclass(ReversedRows)
    with pytest.raises(ValueError, match="must not overlap"):
        _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, cache, torch.arange(2))


def test_glm_nsa_cache_writer_checks_only_live_rows() -> None:
    backing = torch.empty(1024 + 64 * _RECORD_BYTES, dtype=torch.uint8)
    cache = backing[1024:].view(1, 64, _RECORD_BYTES)
    kv_c = backing[:2048].view(torch.bfloat16).view(2, _LATENT_DIM)
    k_pe = kv_c[:, :_ROPE_DIM]
    slots = torch.arange(2)
    with pytest.raises(ValueError, match="must not overlap"):
        _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, cache, slots)
    with pytest.raises(ValueError, match="all tensors must be on CUDA"):
        _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, cache, slots[:1])
    with pytest.raises(ValueError, match="all tensors must be on CUDA"):
        _validate_glm_nsa_mla_cache_writer_args(kv_c[:0], k_pe[:0], cache, slots[:0])


def test_glm_nsa_cache_writer_accepts_fake_storage() -> None:
    with FakeTensorMode():
        kv_c, k_pe, cache, slots = _valid_cpu_glm_nsa_args()
        assert writer._tensor_byte_span(cache) is None
        with pytest.raises(ValueError, match="all tensors must be on CUDA"):
            _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, cache, slots)
        shifted_ok = torch.empty(2 * _LATENT_DIM + 2, dtype=torch.bfloat16)[2:].view(
            2, _LATENT_DIM
        )
        shifted_bad = torch.empty(2 * _LATENT_DIM + 1, dtype=torch.bfloat16)[1:].view(
            2, _LATENT_DIM
        )
        assert writer._base_aligned(shifted_ok, 4)
        assert not writer._base_aligned(shifted_bad, 4)


def test_glm_nsa_kernel_specialization_and_pdl_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ConcatAndCacheGlmNextMlaKernel(64).has_rope is False
    assert ConcatAndCacheGlmNextMlaKernel(64).use_pdl is False
    assert ConcatAndCacheGlmNsaMlaKernel(64).has_rope is True
    assert ConcatAndCacheGlmNsaMlaKernel(64).use_pdl is False
    assert ConcatAndCacheGlmNsaMlaKernel(256, use_pdl=True).use_pdl is True
    assert hasattr(torch.ops.b12x, "concat_and_cache_glm_nsa_mla")

    with pytest.raises(ValueError, match="has_rope is unsupported for dsv41"):
        ConcatAndCacheGlmNextMlaKernel(64, dsv41=True, has_rope=True)

    monkeypatch.setattr(writer, "_to_kernel_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(writer, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    real_pdl = writer._cache_writer_pdl_enabled
    monkeypatch.setattr(
        writer,
        "_cache_writer_pdl_enabled",
        lambda _dev, *, num_tokens=None: real_pdl("cuda:0", num_tokens=num_tokens),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    kv_decode = torch.empty((256, _LATENT_DIM), dtype=torch.bfloat16)
    pe_decode = torch.empty((256, _ROPE_DIM), dtype=torch.bfloat16)
    slots_decode = torch.arange(256, dtype=torch.int64)
    kv_prefill = torch.empty((257, _LATENT_DIM), dtype=torch.bfloat16)
    pe_prefill = torch.empty((257, _ROPE_DIM), dtype=torch.bfloat16)
    slots_prefill = torch.arange(257, dtype=torch.int64)
    cache = torch.empty((5, 64, _RECORD_BYTES), dtype=torch.uint8)

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    k_dec, _, spec_on = writer._glm_nsa_cache_writer_launch(
        kv_decode, pe_decode, cache, slots_decode
    )
    k_pre, _, spec_pre = writer._glm_nsa_cache_writer_launch(
        kv_prefill, pe_prefill, cache, slots_prefill
    )
    assert k_dec.use_pdl is True
    assert k_pre.use_pdl is False
    assert spec_on.version == 1
    assert spec_on.hash_key != spec_pre.hash_key

    # Flat signature stays device-constant across decode and prefill token counts.
    sig_flat_dec = writer._glm_nsa_cache_writer_signature(
        kv_decode, pe_decode, cache, slots_decode, max_tokens=None
    )
    sig_flat_pre = writer._glm_nsa_cache_writer_signature(
        kv_prefill, pe_prefill, cache, slots_prefill, max_tokens=None
    )
    assert sig_flat_dec == sig_flat_pre
    assert sig_flat_dec[3] is True

    sig_prep_dec = writer._glm_nsa_cache_writer_signature(
        kv_decode, pe_decode, cache, slots_decode, max_tokens=256
    )
    sig_prep_pre = writer._glm_nsa_cache_writer_signature(
        kv_prefill, pe_prefill, cache, slots_prefill, max_tokens=257
    )
    assert sig_prep_dec[3] is True
    assert sig_prep_pre[3] is False

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    k_off, _, spec_off = writer._glm_nsa_cache_writer_launch(
        kv_decode, pe_decode, cache, slots_decode
    )
    assert k_off.use_pdl is False
    assert spec_on.hash_key != spec_off.hash_key


@pytest.mark.parametrize("block_size", [64, 256])
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 4096])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_glm_nsa_cache_writer_exact_byte_parity(
    block_size: int,
    num_tokens: int,
    slot_dtype: torch.dtype,
) -> None:
    device = require_sm120()
    generator = torch.Generator(device="cpu").manual_seed(
        10_000 * block_size + 100 * num_tokens + (1 if slot_dtype == torch.int64 else 0)
    )
    kv_c = (torch.randn((num_tokens, _LATENT_DIM), generator=generator) / 4.0).to(
        device=device, dtype=torch.bfloat16
    )
    k_pe = (torch.randn((num_tokens, _ROPE_DIM), generator=generator) / 2.0).to(
        device=device, dtype=torch.bfloat16
    )

    # Include zero-group latents and edge BF16 RoPE bit patterns.
    kv_c[0, :_GROUP_SIZE] = 0.0
    if num_tokens >= 2:
        kv_c[-1].zero_()
        k_pe[0, 0] = -0.0
        k_pe[0, 1] = 0.0

    num_pages = (num_tokens + block_size - 1) // block_size + 2
    capacity = num_pages * block_size
    cache = torch.full(
        (num_pages, block_size, _RECORD_BYTES),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )
    perm = torch.randperm(capacity, generator=generator)[:num_tokens]
    slots = perm.to(device=device, dtype=slot_dtype)

    concat_and_cache_glm_nsa_mla(kv_c, k_pe, cache, slots)
    torch.cuda.synchronize(device)

    expected_records = _pack_glm_nsa_reference(kv_c, k_pe)
    expected_cache = torch.full_like(cache, _SENTINEL)
    expected_cache.view(-1, _RECORD_BYTES).index_copy_(
        0, slots.to(torch.int64), expected_records
    )

    assert torch.equal(cache, expected_cache)

    # Verify unpacked records match the standard NSA reference reader.
    written = cache.view(-1, _RECORD_BYTES).index_select(0, slots.to(torch.int64))
    unpacked = unpack_mla_kv_cache_reference(written.unsqueeze(1))[:, 0]
    latent_cosine = torch.nn.functional.cosine_similarity(
        unpacked[:, :_LATENT_DIM].flatten(), kv_c.float().flatten(), dim=0
    ).item()
    assert latent_cosine > 0.999
    torch.testing.assert_close(
        unpacked[:, _LATENT_DIM:], k_pe.float(), rtol=0.0, atol=0.0
    )


@torch.inference_mode()
def test_glm_nsa_cache_writer_zero_groups_and_verbatim_bf16_rope_bits() -> None:
    device = require_sm120()
    num_tokens = 6
    kv_c = (torch.randn((num_tokens, _LATENT_DIM), device=device) / 4.0).to(
        torch.bfloat16
    )
    # Row 0: all four groups zero.
    kv_c[0].zero_()
    # Rows 1..4: one specific group zeroed per row (including -0.0 on row 2).
    kv_c[1, 0:128].zero_()
    kv_c[2, 128:256].fill_(-0.0)
    kv_c[3, 256:384].zero_()
    kv_c[4, 384:512].zero_()
    # Row 5: all non-zero with exact power-of-2 group amax.
    kv_c[5].fill_(0.5)

    # Exercise arbitrary BF16 bit patterns in k_pe (signed zero, subnormals,
    # normals, max finite BF16) to prove verbatim 16-bit copy.
    raw_u16 = torch.arange(
        num_tokens * _ROPE_DIM, dtype=torch.int32, device=device
    ).remainder(0x7F80)
    raw_u16[0] = 0x0000
    raw_u16[1] = 0x8000  # -0.0
    raw_u16[2] = 0x0001  # smallest positive BF16 subnormal
    raw_u16[3] = 0x8001  # smallest negative BF16 subnormal
    raw_u16[4] = 0x7F7F  # max finite positive BF16
    raw_u16[5] = 0xFF7F  # max finite negative BF16
    k_pe = raw_u16.to(torch.uint16).view(torch.bfloat16).reshape(num_tokens, _ROPE_DIM)

    cache = torch.full(
        (1, 64, _RECORD_BYTES), _SENTINEL, dtype=torch.uint8, device=device
    )
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    concat_and_cache_glm_nsa_mla(kv_c, k_pe, cache, slots)
    torch.cuda.synchronize(device)

    records = cache[0, :num_tokens]
    expected = _pack_glm_nsa_reference(kv_c, k_pe)
    assert torch.equal(records, expected)

    scales = records[:, _SCALE_OFFSET:_ROPE_OFFSET].contiguous().view(torch.float32)
    assert torch.equal(scales[0], torch.ones(4, dtype=torch.float32, device=device))
    for group in range(4):
        assert scales[group + 1, group].item() == 1.0
        assert torch.all(
            records[group + 1, group * _GROUP_SIZE : (group + 1) * _GROUP_SIZE]
            .view(torch.float8_e4m3fn)
            .float()
            == 0.0
        )

    assert torch.equal(
        records[:, _ROPE_OFFSET:],
        k_pe.view(torch.uint8).reshape(num_tokens, _ROPE_DIM * 2),
    )


@pytest.mark.parametrize("block_size", [64, 256])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_glm_nsa_cache_writer_skips_inactive_slots_and_preserves_guards(
    block_size: int,
    slot_dtype: torch.dtype,
) -> None:
    device = require_sm120()
    num_pages = 3
    semantic_page_bytes = block_size * _RECORD_BYTES
    page_tail_bytes = 256
    page_stride = semantic_page_bytes + page_tail_bytes

    # Allocate leading and trailing guard pages plus a padded page tail.
    backing = torch.full(
        (num_pages + 2, page_stride),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )
    cache = torch.as_strided(
        backing[1 : num_pages + 1],
        size=(num_pages, block_size, _RECORD_BYTES),
        stride=(page_stride, _RECORD_BYTES, 1),
    )
    capacity = num_pages * block_size
    huge_slot = 2**30 + 17 if slot_dtype == torch.int32 else 2**40 + 17
    slots = torch.tensor(
        [
            0,
            -1,
            capacity,
            block_size + 5,
            -17,
            huge_slot,
            2 * block_size + 3,
            capacity + 9,
        ],
        dtype=slot_dtype,
        device=device,
    )
    num_tokens = int(slots.shape[0])
    kv_c = (torch.randn((num_tokens, _LATENT_DIM), device=device) / 4.0).to(
        torch.bfloat16
    )
    k_pe = (torch.randn((num_tokens, _ROPE_DIM), device=device) / 2.0).to(
        torch.bfloat16
    )

    concat_and_cache_glm_nsa_mla(kv_c, k_pe, cache, slots)
    torch.cuda.synchronize(device)

    # Guard pages and padded page tails remain untouched.
    assert torch.all(backing[0] == _SENTINEL)
    assert torch.all(backing[-1] == _SENTINEL)
    assert torch.all(backing[1 : num_pages + 1, semantic_page_bytes:] == _SENTINEL)

    changed = (cache != _SENTINEL).any(dim=-1).nonzero(as_tuple=False)
    expected_changed = torch.tensor(
        [[0, 0], [1, 5], [2, 3]], dtype=torch.int64, device=device
    )
    assert torch.equal(changed, expected_changed)

    active_tokens = torch.tensor([0, 3, 6], dtype=torch.int64, device=device)
    expected_records = _pack_glm_nsa_reference(
        kv_c.index_select(0, active_tokens),
        k_pe.index_select(0, active_tokens),
    )
    actual_records = torch.stack((cache[0, 0], cache[1, 5], cache[2, 3]))
    assert torch.equal(actual_records, expected_records)

    # Zero-token invocation is a no-op.
    before = backing.clone()
    concat_and_cache_glm_nsa_mla(
        kv_c[:0],
        k_pe[:0],
        cache,
        torch.empty((0,), dtype=slot_dtype, device=device),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(backing, before)


@pytest.mark.parametrize("block_size", [64, 256])
@torch.inference_mode()
def test_glm_nsa_cache_writer_non_contiguous_row_strides(block_size: int) -> None:
    device = require_sm120()
    num_tokens = 19
    num_pages = 2
    slots = torch.tensor(
        [0, 3, 7, 15, block_size - 1, block_size, block_size + 11, -1]
        + [block_size + 20 + i for i in range(num_tokens - 8)],
        dtype=torch.int64,
        device=device,
    )

    # Case 1: kv_c and k_pe are views of a single [num_tokens, 576] tensor.
    combined = (
        torch.randn((num_tokens, _LATENT_DIM + _ROPE_DIM), device=device) / 4.0
    ).to(torch.bfloat16)
    kv_c_packed = combined[:, :_LATENT_DIM]
    k_pe_packed = combined[:, _LATENT_DIM:]
    assert not kv_c_packed.is_contiguous()
    assert not k_pe_packed.is_contiguous()
    assert kv_c_packed.stride() == (576, 1)
    assert k_pe_packed.stride() == (576, 1)

    cache1 = torch.full(
        (num_pages, block_size, _RECORD_BYTES),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )
    concat_and_cache_glm_nsa_mla(kv_c_packed, k_pe_packed, cache1, slots)
    torch.cuda.synchronize(device)

    valid_mask = slots >= 0
    expected1 = torch.full_like(cache1, _SENTINEL)
    expected1.view(-1, _RECORD_BYTES).index_copy_(
        0,
        slots[valid_mask],
        _pack_glm_nsa_reference(kv_c_packed[valid_mask], k_pe_packed[valid_mask]),
    )
    assert torch.equal(cache1, expected1)

    # Case 2: independently padded non-contiguous buffers with non-zero canary tails
    # and shifted (still 4-byte aligned) k_pe starting offset.
    kv_c_buf = torch.full((num_tokens, 592), 123.0, dtype=torch.bfloat16, device=device)
    kv_c_buf[:, :_LATENT_DIM].copy_(kv_c_packed)
    k_pe_buf = torch.full((num_tokens, 132), -99.0, dtype=torch.bfloat16, device=device)
    k_pe_buf[:, 4 : 4 + _ROPE_DIM].copy_(k_pe_packed)
    kv_c_strided = kv_c_buf[:, :_LATENT_DIM]
    k_pe_strided = k_pe_buf[:, 4 : 4 + _ROPE_DIM]
    assert kv_c_strided.stride() == (592, 1)
    assert k_pe_strided.stride() == (132, 1)

    cache2 = torch.full_like(cache1, _SENTINEL)
    concat_and_cache_glm_nsa_mla(kv_c_strided, k_pe_strided, cache2, slots)
    torch.cuda.synchronize(device)
    assert torch.equal(cache2, cache1)


@pytest.mark.parametrize("block_size", [64, 256])
@torch.inference_mode()
def test_glm_nsa_cache_writer_cuda_graph_capture_and_replay(
    block_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm120()
    num_pages = 3
    cache = torch.full(
        (num_pages, block_size, _RECORD_BYTES),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )

    # Verify capture-time compile miss fails closed instead of JIT compiling.
    clear_glm_nsa_mla_kv_cache_kernel_cache()
    warm_kv_c = torch.zeros((4, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    warm_k_pe = torch.zeros((4, _ROPE_DIM), dtype=torch.bfloat16, device=device)
    warm_slots = torch.arange(4, dtype=torch.int64, device=device)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(
            RuntimeError, match="compile miss during CUDA graph capture"
        ):
            concat_and_cache_glm_nsa_mla(warm_kv_c, warm_k_pe, cache, warm_slots)

    # Warm up on 4 tokens, then capture on 16 tokens to verify batch-size reuse.
    concat_and_cache_glm_nsa_mla(warm_kv_c, warm_k_pe, cache, warm_slots)
    torch.cuda.synchronize(device)

    graph_tokens = 16
    kv_c = (torch.randn((graph_tokens, _LATENT_DIM), device=device) / 4.0).to(
        torch.bfloat16
    )
    k_pe = (torch.randn((graph_tokens, _ROPE_DIM), device=device) / 2.0).to(
        torch.bfloat16
    )
    slots = torch.tensor(
        [0, 1, -1, 5, block_size, block_size + 2, -1, block_size + 7]
        + [2 * block_size + i for i in range(8)],
        dtype=torch.int64,
        device=device,
    )

    cache.fill_(_SENTINEL)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        concat_and_cache_glm_nsa_mla(kv_c, k_pe, cache, slots)
    torch.cuda.synchronize(device)

    # Replay 1: mutate inputs and slot assignments in-place, including a zero group.
    kv_c.copy_(
        (torch.randn((graph_tokens, _LATENT_DIM), device=device) / 3.0).to(
            torch.bfloat16
        )
    )
    kv_c[0, :_GROUP_SIZE].zero_()
    k_pe.copy_(
        (torch.randn((graph_tokens, _ROPE_DIM), device=device) / 2.0).to(torch.bfloat16)
    )
    slots.copy_(
        torch.tensor(
            [-1, 9, 10, -1, block_size + 1, block_size + 9, 2 * block_size + 4, -1]
            + [block_size + 12 + i for i in range(8)],
            dtype=torch.int64,
            device=device,
        )
    )
    cache.fill_(_SENTINEL)
    torch.cuda.synchronize(device)
    allocator_before = _allocator_counters(device)
    graph.replay()
    torch.cuda.synchronize(device)

    assert _allocator_counters(device) == allocator_before

    valid = slots >= 0
    expected_replay1 = torch.full_like(cache, _SENTINEL)
    expected_replay1.view(-1, _RECORD_BYTES).index_copy_(
        0,
        slots[valid],
        _pack_glm_nsa_reference(kv_c[valid], k_pe[valid]),
    )
    assert torch.equal(cache, expected_replay1)

    # Replay 2: negate inputs and flip active slots again.
    kv_c.neg_()
    k_pe.neg_()
    slots.copy_(
        torch.tensor(
            [2, -1, 4, 6, -1, block_size + 3, block_size + 5, 2 * block_size]
            + [-1] * 8,
            dtype=torch.int64,
            device=device,
        )
    )
    cache.fill_(_SENTINEL)
    torch.cuda.synchronize(device)
    allocator_before = _allocator_counters(device)
    graph.replay()
    torch.cuda.synchronize(device)

    assert _allocator_counters(device) == allocator_before

    valid2 = slots >= 0
    expected_replay2 = torch.full_like(cache, _SENTINEL)
    expected_replay2.view(-1, _RECORD_BYTES).index_copy_(
        0,
        slots[valid2],
        _pack_glm_nsa_reference(kv_c[valid2], k_pe[valid2]),
    )
    assert torch.equal(cache, expected_replay2)
    graph.reset()


@pytest.mark.parametrize("block_size", [64, 256])
@pytest.mark.parametrize("max_tokens", [16, 512])
@torch.inference_mode()
def test_glm_nsa_prepared_fake_compile_and_direct_run(
    block_size: int,
    max_tokens: int,
) -> None:
    device = require_sm120()
    clear_glm_nsa_mla_kv_cache_kernel_cache()

    with FakeTensorMode():
        fake_kv_c = torch.empty(
            (max_tokens, _LATENT_DIM), dtype=torch.bfloat16, device=device
        )
        fake_k_pe = torch.empty(
            (max_tokens, _ROPE_DIM), dtype=torch.bfloat16, device=device
        )
        fake_cache = torch.empty(
            (4, block_size, _RECORD_BYTES), dtype=torch.uint8, device=device
        )
        fake_slots = torch.empty((max_tokens,), dtype=torch.int64, device=device)
        compiled = _compile_glm_nsa_mla_cache_writer(
            fake_kv_c,
            fake_k_pe,
            fake_cache,
            fake_slots,
            max_tokens=max_tokens,
        )

    num_tokens = 11
    kv_c = (torch.randn((num_tokens, _LATENT_DIM), device=device) / 4.0).to(
        torch.bfloat16
    )
    k_pe = (torch.randn((num_tokens, _ROPE_DIM), device=device) / 2.0).to(
        torch.bfloat16
    )
    cache = torch.full(
        (2, block_size, _RECORD_BYTES),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )
    slots = torch.tensor(
        [0, 4, -1, 13, block_size + 2, block_size + 7, -1, 19, 25, block_size + 1, 31],
        dtype=torch.int64,
        device=device,
    )
    args = _glm_nsa_cache_writer_args(kv_c, k_pe, cache, slots)
    run_compiled(compiled, args)
    torch.cuda.synchronize(device)

    valid = slots >= 0
    expected = torch.full_like(cache, _SENTINEL)
    expected.view(-1, _RECORD_BYTES).index_copy_(
        0,
        slots[valid],
        _pack_glm_nsa_reference(kv_c[valid], k_pe[valid]),
    )
    assert torch.equal(cache, expected)


@pytest.mark.parametrize("block_size", [64, 256])
@torch.inference_mode()
def test_glm_next_528b_regression_and_prefix_byte_identity(block_size: int) -> None:
    device = require_sm120()
    num_tokens = 37
    num_pages = 2
    kv_c = (torch.randn((num_tokens, _LATENT_DIM), device=device) / 4.0).to(
        torch.bfloat16
    )
    kv_c[0, :_GROUP_SIZE].zero_()
    kv_c[3].zero_()
    k_pe = (torch.randn((num_tokens, _ROPE_DIM), device=device) / 2.0).to(
        torch.bfloat16
    )
    slots = torch.tensor(
        [i * 2 if i % 5 != 2 else -1 for i in range(num_tokens)],
        dtype=torch.int64,
        device=device,
    )

    # Prepared 528-byte GLM_NEXT path with padded page tail.
    semantic_next_bytes = block_size * _GLM_NEXT_RECORD_BYTES
    next_page_stride = semantic_next_bytes + 512
    next_backing = torch.full(
        (num_pages, next_page_stride),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )
    cache_next = torch.as_strided(
        next_backing,
        size=(num_pages, block_size, _GLM_NEXT_RECORD_BYTES),
        stride=(next_page_stride, _GLM_NEXT_RECORD_BYTES, 1),
    )
    plan = sparse_mla.plan_cache_writer(kv_c, cache_next, slots)
    sparse_mla.concat_and_cache_glm_next_mla(kv_c, cache_next, slots, plan=plan)

    # 656-byte GLM_NSA path on the exact same latent and slots.
    cache_nsa = torch.full(
        (num_pages, block_size, _RECORD_BYTES),
        _SENTINEL,
        dtype=torch.uint8,
        device=device,
    )
    concat_and_cache_glm_nsa_mla(kv_c, k_pe, cache_nsa, slots)
    torch.cuda.synchronize(device)

    # GLM_NEXT padded tail stays untouched.
    assert torch.all(next_backing[:, semantic_next_bytes:] == _SENTINEL)

    # The 528-byte latent+scale prefix is byte-identical across both writers,
    # including untouched sentinel slots.
    assert torch.equal(cache_nsa[:, :, :_GLM_NEXT_RECORD_BYTES], cache_next)

    # And the 656-byte GLM_NSA record matches the PyTorch reference byte-for-byte.
    valid = slots >= 0
    expected_nsa = torch.full_like(cache_nsa, _SENTINEL)
    expected_nsa.view(-1, _RECORD_BYTES).index_copy_(
        0,
        slots[valid],
        _pack_glm_nsa_reference(kv_c[valid], k_pe[valid]),
    )
    assert torch.equal(cache_nsa, expected_nsa)
