"""CPU and GPU tests for hardware-L2-scaled mHC fused chunk sizing in norm/mhc/_impl.py."""

from __future__ import annotations

from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x.norm import mhc
from b12x.norm.mhc import _alias, _impl
from b12x.norm.mhc._tuning import MhcConfig, MhcQuery, TUNING
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.mhc import make_inputs, pre_reference

from ..conftest import require_b12x


_MIB = 1024 * 1024


class _FakeCudaTensor:
    """Minimal CUDA-shaped tensor double backed by a meta tensor (zero CUDA allocations)."""

    def __init__(
        self,
        backing: torch.Tensor,
        *,
        device: torch.device = torch.device("cuda", 0),
    ) -> None:
        self._backing = backing
        self.device = device

    @property
    def shape(self) -> torch.Size:
        return self._backing.shape

    @property
    def ndim(self) -> int:
        return self._backing.ndim

    @property
    def dtype(self) -> torch.dtype:
        return self._backing.dtype

    def numel(self) -> int:
        return self._backing.numel()

    def stride(self):
        return self._backing.stride()

    def storage_offset(self) -> int:
        return self._backing.storage_offset()

    def element_size(self) -> int:
        return self._backing.element_size()

    def is_contiguous(self) -> bool:
        return self._backing.is_contiguous()

    def data_ptr(self) -> int:
        return 0

    def __getitem__(self, item) -> _FakeCudaTensor:
        return _FakeCudaTensor(self._backing[item], device=self.device)


def _fake_cuda_empty(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device = torch.device("cuda", 0),
) -> _FakeCudaTensor:
    return _FakeCudaTensor(
        torch.empty(shape, dtype=dtype, device="meta"), device=device
    )


def _patch_fake_overlaps(monkeypatch) -> None:
    def _fake_overlaps(left, right) -> bool:
        l_tensor = left._backing if isinstance(left, _FakeCudaTensor) else left
        r_tensor = right._backing if isinstance(right, _FakeCudaTensor) else right
        return _alias.overlaps(l_tensor, r_tensor)

    monkeypatch.setattr(_impl, "overlaps", _fake_overlaps)


def _make_fake_mhc_state(
    *,
    operation: str,
    max_tokens: int,
    hidden_size: int,
    device: torch.device,
    backend: str = "tf32_fused",
    k_splits: int = 8,
    tile_m: int = 64,
    launchers: dict,
) -> _impl._MhcState:
    caps = _impl.B12XMHCScratchCaps(
        device=device,
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        dtype=torch.bfloat16,
    )
    query = MhcQuery(
        operation=operation,
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        dtype="bfloat16",
        split_k=caps.split_k,
        expanded_residual=(operation == "pre"),
        has_norm_weight=False,
        norm_weight_dtype="none",
        has_fn_bf16=False,
        collapse_weighted=False,
        lagged_mix=False,
        rms_eps=1.0e-5,
        hc_eps=1.0e-6,
        sinkhorn_iters=20,
        norm_eps=0.0,
    )
    config = MhcConfig(
        backend=backend,
        projection_tile_m=tile_m,
        projection_tile_n=32,
        projection_tile_k=32,
        projection_num_stages=2,
        projection_num_m_warps=1,
        projection_num_n_warps=1,
        projection_k_splits=k_splits,
    )
    return _impl._MhcState(
        caps=caps,
        layout=_impl._MHCScratchLayout(nbytes=0, partials_offset_bytes=0),
        _scratch_specs=(),
        config=config,
        query=query,
        launchers=launchers,
    )


def _invoke_fake_mhc(
    *,
    operation: str,
    state: _impl._MhcState,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    residual: _FakeCudaTensor | None = None,
    residual_out: _FakeCudaTensor | None = None,
) -> None:
    if residual is None:
        residual = _fake_cuda_empty(
            (tokens, _impl.MHC_MULT, hidden_size),
            dtype=torch.bfloat16,
            device=device,
        )
    if residual_out is None:
        residual_out = _fake_cuda_empty(
            (tokens, _impl.MHC_MULT, hidden_size),
            dtype=torch.bfloat16,
            device=device,
        )
    fn = _fake_cuda_empty(
        (_impl.MHC_MIXES, _impl.MHC_MULT * hidden_size),
        dtype=torch.float32,
        device=device,
    )
    hc_scale = _fake_cuda_empty((3,), dtype=torch.float32, device=device)
    hc_base = _fake_cuda_empty((_impl.MHC_MIXES,), dtype=torch.float32, device=device)
    partials = _fake_cuda_empty(
        (tokens, *state.partial_shape), dtype=torch.float32, device=device
    )
    binding = _impl.B12XMHCBinding(
        state=state,
        partials=partials,
        out=residual_out,
        y=_fake_cuda_empty((tokens, hidden_size), dtype=torch.bfloat16, device=device),
        post_buffer=_fake_cuda_empty(
            (tokens, _impl.MHC_MULT), dtype=torch.float32, device=device
        ),
        comb_buffer=_fake_cuda_empty(
            (tokens, _impl.MHC_MULT, _impl.MHC_MULT),
            dtype=torch.float32,
            device=device,
        ),
    )
    if operation == "pre":
        _impl._b12x_mhc_pre_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps=1.0e-5,
            hc_eps=1.0e-6,
            sinkhorn_iters=20,
            binding=binding,
            _state=state,
        )
    else:
        x = _fake_cuda_empty((tokens, hidden_size), dtype=torch.bfloat16, device=device)
        prev_post = _fake_cuda_empty(
            (tokens, _impl.MHC_MULT), dtype=torch.float32, device=device
        )
        prev_comb = _fake_cuda_empty(
            (tokens, _impl.MHC_MULT, _impl.MHC_MULT),
            dtype=torch.float32,
            device=device,
        )
        _impl._b12x_mhc_post_pre_impl(
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            hc_scale,
            hc_base,
            rms_eps=1.0e-5,
            hc_eps=1.0e-6,
            sinkhorn_iters=20,
            binding=binding,
            _state=state,
        )


def test_fused_l2_chunk_tokens_preserves_legacy_for_96_and_128_mib_and_fallbacks():
    """96+ MiB L2 discrete GPUs and unspecified/CPU devices preserve exact legacy chunk sizes."""
    expected_legacy = {
        2048: 2944,
        4096: 1408,
        5120: 1152,
        7168: 832,
    }
    for hidden_size, expected in expected_legacy.items():
        assert _impl._fused_l2_chunk_tokens(hidden_size) == expected
        assert _impl._fused_l2_chunk_tokens(hidden_size, device=None) == expected
        assert (
            _impl._fused_l2_chunk_tokens(hidden_size, device=torch.device("cpu"))
            == expected
        )
        assert (
            _impl._fused_l2_chunk_tokens(hidden_size, device=torch.device("meta"))
            == expected
        )
        for l2_bytes in (96 * _MIB, 128 * _MIB, 192 * _MIB, 0, -1):
            assert (
                _impl._fused_l2_chunk_tokens(hidden_size, l2_cache_bytes=l2_bytes)
                == expected
            )
            assert (
                _impl._fused_l2_chunk_tokens(
                    hidden_size,
                    l2_cache_bytes=l2_bytes,
                    tokens=2048,
                    k_splits=8,
                    active_sms=170,
                )
                == expected
            )


@pytest.mark.parametrize(
    ("l2_mib", "expected_by_hidden"),
    [
        (24, {2048: 512, 4096: 256, 5120: 192, 7168: 128}),
        (32, {2048: 704, 4096: 320, 5120: 256, 7168: 192}),
        (48, {2048: 1088, 4096: 512, 5120: 384, 7168: 256}),
        (64, {2048: 1472, 4096: 704, 5120: 576, 7168: 384}),
        (96, {2048: 2944, 4096: 1408, 5120: 1152, 7168: 832}),
        (128, {2048: 2944, 4096: 1408, 5120: 1152, 7168: 832}),
    ],
)
def test_fused_l2_chunk_tokens_scales_proportionally_across_l2_sizes(
    l2_mib: int, expected_by_hidden: dict[int, int]
):
    """Base L2 chunk tokens scale proportionally on <96 MiB L2 GPUs while staying 64-aligned."""
    l2_bytes = l2_mib * _MIB
    for hidden_size, expected in expected_by_hidden.items():
        chunk = _impl._fused_l2_chunk_tokens(hidden_size, l2_cache_bytes=l2_bytes)
        assert chunk == expected
        assert chunk % 64 == 0
        assert chunk >= 64
        if l2_mib < 96:
            residual_chunk_bytes = chunk * _impl.MHC_MULT * hidden_size * 2
            budget_bytes = (46 * _MIB * l2_bytes) // (128 * _MIB)
            assert residual_chunk_bytes <= budget_bytes


def test_fused_l2_chunk_tokens_l2_fit_skip_and_wave_floor():
    """Smaller-L2 GPUs skip chunking when residual_out fits in L2 and enforce a 1-wave floor."""
    l2_24 = 24 * _MIB
    # Total residual_out <= 24 MiB -> skip chunking (return tokens).
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=l2_24, tokens=512, k_splits=4, active_sms=48
        )
        == 512
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=l2_24, tokens=768, k_splits=8, active_sms=40
        )
        == 768
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            5120, l2_cache_bytes=l2_24, tokens=512, k_splits=5, active_sms=48
        )
        == 512
    )

    # Full-wave floor prevents SM starvation on low k_splits (ks=1/3/4/6 on 48 SMs).
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=l2_24, tokens=2048, k_splits=1, active_sms=48
        )
        == 1408
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=l2_24, tokens=2048, k_splits=3, active_sms=48
        )
        == 1024
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            5120, l2_cache_bytes=l2_24, tokens=768, k_splits=4, active_sms=48
        )
        == 768
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            5120, l2_cache_bytes=l2_24, tokens=2048, k_splits=6, active_sms=48
        )
        == 512
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            7168, l2_cache_bytes=l2_24, tokens=512, k_splits=4, active_sms=48
        )
        == 768
    )

    # At ks=8 on GB10: 48 SMs -> 384, 44 SMs -> 384, 40 SMs -> 320 across H=4096/5120/7168.
    for hidden_size in (4096, 5120, 7168):
        assert (
            _impl._fused_l2_chunk_tokens(
                hidden_size,
                l2_cache_bytes=l2_24,
                tokens=1024,
                k_splits=8,
                active_sms=48,
            )
            == 384
        )
        assert (
            _impl._fused_l2_chunk_tokens(
                hidden_size,
                l2_cache_bytes=l2_24,
                tokens=1024,
                k_splits=8,
                active_sms=44,
            )
            == 384
        )
        assert (
            _impl._fused_l2_chunk_tokens(
                hidden_size,
                l2_cache_bytes=l2_24,
                tokens=1024,
                k_splits=8,
                active_sms=40,
            )
            == 320
        )

    # Higher k_splits=16 drops wave floor to 192; L2 target (256 at H=4096) dominates.
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=l2_24, tokens=1024, k_splits=16, active_sms=48
        )
        == 256
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            5120, l2_cache_bytes=l2_24, tokens=1024, k_splits=16, active_sms=48
        )
        == 192
    )

    # Wave floor never exceeds legacy chunk size (e.g., ks=1 on H=7168 caps at 832).
    assert (
        _impl._fused_l2_chunk_tokens(
            7168, l2_cache_bytes=l2_24, tokens=2048, k_splits=1, active_sms=48
        )
        == 832
    )

    # Mid-range Blackwell SKUs: 48 MiB / 70 SMs -> 576; 64 MiB / 84 SMs -> 704.
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=48 * _MIB, tokens=2048, k_splits=8, active_sms=70
        )
        == 576
    )
    assert (
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=64 * _MIB, tokens=4096, k_splits=8, active_sms=84
        )
        == 704
    )


def test_fused_l2_chunk_tokens_monotonic_and_respects_floor():
    """Chunk sizing is monotonically non-decreasing in L2 capacity and enforces alignment floor."""
    l2_grid = [4, 8, 12, 16, 24, 32, 48, 64, 72, 95, 96, 128]
    for hidden_size in (2048, 4096, 5120, 7168):
        for align in (64, 128):
            chunks = [
                _impl._fused_l2_chunk_tokens(
                    hidden_size, l2_cache_bytes=l2_mib * _MIB, align=align
                )
                for l2_mib in l2_grid
            ]
            assert chunks == sorted(chunks)
            assert all(c >= align and c % align == 0 for c in chunks)

            wave_chunks = [
                _impl._fused_l2_chunk_tokens(
                    hidden_size,
                    l2_cache_bytes=l2_mib * _MIB,
                    align=align,
                    k_splits=8,
                    active_sms=48,
                )
                for l2_mib in l2_grid
            ]
            assert wave_chunks == sorted(wave_chunks)
            assert all(c >= align and c % align == 0 for c in wave_chunks)

    # With explicit tokens=1536, chunk size stays bounded by legacy_tokens and monotonic in L2.
    tok_chunks = [
        _impl._fused_l2_chunk_tokens(
            4096, l2_cache_bytes=l2_mib * _MIB, tokens=1536, k_splits=8, active_sms=48
        )
        for l2_mib in l2_grid
    ]
    assert tok_chunks == sorted(tok_chunks)
    assert max(tok_chunks) == 1408

    assert _impl._fused_l2_chunk_tokens(16384, l2_cache_bytes=2 * _MIB) == 64
    assert (
        _impl._fused_l2_chunk_tokens(16384, l2_cache_bytes=2 * _MIB, align=128) == 128
    )


@pytest.mark.parametrize(
    ("l2_mib", "expected_by_hidden"),
    [
        (24, {2048: 512, 4096: 256, 5120: 128, 7168: 128}),
        (48, {2048: 1024, 4096: 512, 5120: 384, 7168: 256}),
        (96, {2048: 2944, 4096: 1408, 5120: 1152, 7168: 768}),
        (128, {2048: 2944, 4096: 1408, 5120: 1152, 7168: 768}),
    ],
)
def test_fused_l2_chunk_tokens_mxfp8_128_alignment(
    l2_mib: int, expected_by_hidden: dict[int, int]
):
    """MXFP8 128-token alignment produces exact disjoint 128-row scale-MMA chunk slices."""
    l2_bytes = l2_mib * _MIB
    for hidden_size, expected in expected_by_hidden.items():
        chunk_128 = _impl._fused_l2_chunk_tokens(
            hidden_size, l2_cache_bytes=l2_bytes, align=128
        )
        assert chunk_128 == expected
        assert chunk_128 % 128 == 0
        chunk_64 = _impl._fused_l2_chunk_tokens(hidden_size, l2_cache_bytes=l2_bytes)
        assert max(128, (chunk_64 // 128) * 128) == chunk_128

        tokens = chunk_128 * 2 + 37
        k_tiles = hidden_size // 128
        total_scale_bytes = _impl._mxfp8_scale_mma_nbytes(tokens, hidden_size)
        prev_end = 0
        for st in range(0, tokens, chunk_128):
            en = min(st + chunk_128, tokens)
            scale_start = (st // 128) * k_tiles * 512
            scale_end = ((en + 127) // 128) * k_tiles * 512
            assert scale_start == prev_end
            assert scale_end - scale_start == _impl._mxfp8_scale_mma_nbytes(
                en - st, hidden_size
            )
            prev_end = scale_end
        assert prev_end == total_scale_bytes


def test_fused_l2_chunk_tokens_rejects_invalid_arguments():
    """Invalid hidden_size, align, tokens, k_splits, tile_m, active_sms, or bool args raise."""
    with pytest.raises(ValueError, match="hidden_size"):
        _impl._fused_l2_chunk_tokens(0)
    with pytest.raises(ValueError, match="hidden_size"):
        _impl._fused_l2_chunk_tokens(True)
    with pytest.raises(ValueError, match="align"):
        _impl._fused_l2_chunk_tokens(4096, align=0)
    with pytest.raises(ValueError, match="align"):
        _impl._fused_l2_chunk_tokens(4096, align=False)
    with pytest.raises(ValueError, match="l2_cache_bytes"):
        _impl._fused_l2_chunk_tokens(4096, l2_cache_bytes=True)
    with pytest.raises(ValueError, match="tokens"):
        _impl._fused_l2_chunk_tokens(4096, tokens=-1)
    with pytest.raises(ValueError, match="k_splits"):
        _impl._fused_l2_chunk_tokens(4096, k_splits=0)
    with pytest.raises(ValueError, match="tile_m"):
        _impl._fused_l2_chunk_tokens(4096, tile_m=0)
    with pytest.raises(ValueError, match="active_sms"):
        _impl._fused_l2_chunk_tokens(4096, active_sms=0)


def test_resolve_device_l2_cpu_only_assertion_error_and_no_lazy_init(monkeypatch):
    """CPU-only AssertionError and uninitialized CUDA never crash or trigger lazy init."""
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(_impl, "_DEVICE_ACTIVE_SMS", {})

    def _raise_assertion(ordinal):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _raise_assertion)
    assert _impl._resolve_device_l2_cache_bytes(torch.device("cuda", 0)) is None
    assert _impl._resolve_device_active_sms(torch.device("cuda", 0)) is None
    assert _impl._fused_l2_chunk_tokens(4096, device=torch.device("cuda", 0)) == 1408
    assert _impl._fused_l2_chunk_tokens(5120, device="cuda:0") == 1152

    called = []

    def _forbidden_props(ordinal):
        called.append(ordinal)
        return SimpleNamespace(L2_cache_size=24 * _MIB, multi_processor_count=48)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbidden_props)
    monkeypatch.setattr(_impl, "_TORCH_GET_DEVICE_PROPERTIES", _forbidden_props)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _impl._resolve_device_l2_cache_bytes("cuda:0") is None
    assert _impl._resolve_device_active_sms("cuda:0") is None
    assert called == []

    def _forbidden_current_device():
        raise AssertionError("current_device() must not trigger CUDA lazy init")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", _forbidden_current_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _impl._resolve_device_l2_cache_bytes("cuda") is None
    assert _impl._resolve_device_l2_cache_bytes(torch.device("cuda")) is None
    assert _impl._resolve_device_l2_cache_bytes(None) is None
    assert _impl._resolve_device_l2_cache_bytes("cpu") is None
    assert _impl._resolve_device_l2_cache_bytes("meta") is None
    assert _impl._resolve_device_l2_cache_bytes(-1) is None
    assert _impl._resolve_device_l2_cache_bytes(True) is None
    assert called == []

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert _impl._resolve_device_l2_cache_bytes("cuda") == 24 * _MIB
    assert called == [0]


def test_resolve_device_l2_uses_offline_compile_ordinal_without_lazy_init(monkeypatch):
    """Offline compile workers resolve index-less cuda via _OFFLINE_COMPILE_DEVICE_ORDINAL."""
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(_impl, "_DEVICE_ACTIVE_SMS", {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected current_device()")),
    )
    seen = []

    def _fake_props(ordinal):
        seen.append(ordinal)
        return SimpleNamespace(L2_cache_size=48 * _MIB, multi_processor_count=70)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props)
    fake_compiler = SimpleNamespace(_OFFLINE_COMPILE_DEVICE_ORDINAL=2)
    monkeypatch.setitem(sys.modules, "b12x._lib.compiler", fake_compiler)

    assert _impl._resolve_device_l2_cache_bytes("cuda") == 48 * _MIB
    assert seen == [2]
    assert _impl._fused_l2_chunk_tokens(4096, device="cuda") == 512


def test_resolve_device_l2_memoizes_per_ordinal_and_isolates_monkeypatches(monkeypatch):
    """Unpatched queries memoize once per ordinal; monkeypatched callers stay isolated."""
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    calls: list[int] = []
    l2_by_ordinal = {0: 24 * _MIB, 1: 96 * _MIB}

    def _real_like_props(ordinal: int):
        calls.append(ordinal)
        return SimpleNamespace(L2_cache_size=l2_by_ordinal[ordinal])

    monkeypatch.setattr(torch.cuda, "get_device_properties", _real_like_props)
    monkeypatch.setattr(_impl, "_TORCH_GET_DEVICE_PROPERTIES", _real_like_props)

    assert _impl._fused_l2_chunk_tokens(4096, device=torch.device("cuda", 0)) == 256
    assert _impl._fused_l2_chunk_tokens(5120, device=torch.device("cuda", 0)) == 192
    assert _impl._fused_l2_chunk_tokens(4096, device="cuda:0") == 256
    assert calls == [0]

    assert _impl._fused_l2_chunk_tokens(4096, device=torch.device("cuda", 1)) == 1408
    assert _impl._fused_l2_chunk_tokens(5120, device=1) == 1152
    assert calls == [0, 1]

    patched_calls: list[int] = []

    def _patched_props(ordinal: int):
        patched_calls.append(ordinal)
        return SimpleNamespace(L2_cache_size=48 * _MIB)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _patched_props)
    assert _impl._fused_l2_chunk_tokens(4096, device="cuda:0") == 512
    assert patched_calls == [0]
    assert _impl._DEVICE_L2_CACHE_BYTES[0] == 24 * _MIB


@pytest.mark.parametrize("operation", ["pre", "post_pre"])
@pytest.mark.parametrize(
    ("l2_mib", "sms", "k_splits", "tokens", "hidden_size", "expected_chunk_sizes"),
    [
        # 24 MiB GB10 (48 SMs): L2-fit / wave-floor keeps M=512,768 unchunked; M>=896 chunks at 384.
        (24, 48, 4, 512, 4096, [512]),
        (24, 48, 4, 768, 4096, [768]),
        (24, 48, 4, 768, 5120, [768]),
        (24, 48, 4, 1024, 4096, [768, 256]),
        (24, 48, 6, 1024, 4096, [512, 512]),
        (24, 48, 8, 1024, 4096, [384, 384, 256]),
        (24, 48, 8, 2048, 4096, [384, 384, 384, 384, 384, 128]),
        (24, 48, 8, 1024, 5120, [384, 384, 256]),
        (24, 48, 8, 1024, 7168, [384, 384, 256]),
        # 24 MiB GB10 (40 SMs): M=768 H=4096 fits in 24 MiB L2 (unchunked); M=1024 chunks at 320.
        (24, 40, 8, 768, 4096, [768]),
        (24, 40, 8, 768, 5120, [320, 320, 128]),
        (24, 40, 8, 1024, 4096, [320, 320, 320, 64]),
        # 48 MiB (70 SMs): M=2048 H=4096 chunks at 576.
        (48, 70, 8, 2048, 4096, [576, 576, 576, 320]),
        # 96 MiB and 128 MiB discrete GPUs preserve exact legacy chunking.
        (96, 170, 8, 1024, 4096, [1024]),
        (96, 170, 8, 2048, 4096, [1408, 640]),
        (128, 188, 8, 1024, 4096, [1024]),
        (128, 188, 8, 2048, 4096, [1408, 640]),
        (128, 188, 8, 1024, 5120, [1024]),
    ],
)
def test_mhc_pre_and_post_pre_impl_chunk_wiring_by_hardware_l2(
    monkeypatch,
    operation: str,
    l2_mib: int,
    sms: int,
    k_splits: int,
    tokens: int,
    hidden_size: int,
    expected_chunk_sizes: list[int],
):
    """Live _b12x_mhc_pre_impl and _b12x_mhc_post_pre_impl chunking tracks L2 and active SMs."""
    _patch_fake_overlaps(monkeypatch)
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(_impl, "_DEVICE_ACTIVE_SMS", {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(
            L2_cache_size=l2_mib * _MIB, multi_processor_count=sms
        ),
    )

    partial_chunks: list[int] = []
    finalize_chunks: list[int] = []

    def _record_partial(**kwargs):
        partial_chunks.append(int(kwargs["residual"].shape[0]))
        assert int(kwargs["out"].shape[0]) == int(kwargs["residual"].shape[0])
        assert int(kwargs["partials"].shape[0]) == int(kwargs["residual"].shape[0])

    def _record_finalize(**kwargs):
        finalize_chunks.append(int(kwargs["residual"].shape[0]))
        assert int(kwargs["y"].shape[0]) == int(kwargs["residual"].shape[0])
        assert int(kwargs["post"].shape[0]) == int(kwargs["residual"].shape[0])
        assert int(kwargs["comb"].shape[0]) == int(kwargs["residual"].shape[0])
        assert int(kwargs["partials"].shape[0]) == int(kwargs["residual"].shape[0])

    device = torch.device("cuda", 0)
    state = _make_fake_mhc_state(
        operation=operation,
        max_tokens=tokens,
        hidden_size=hidden_size,
        device=device,
        k_splits=k_splits,
        launchers={"partial": _record_partial, "finalize": _record_finalize},
    )
    _invoke_fake_mhc(
        operation=operation,
        state=state,
        tokens=tokens,
        hidden_size=hidden_size,
        device=device,
    )
    assert partial_chunks == expected_chunk_sizes
    assert finalize_chunks == expected_chunk_sizes


def test_mhc_impl_disables_chunking_for_non_tf32_fused_backend(monkeypatch):
    """Non-tf32_fused backends stay unchunked even on 24 MiB L2 GPUs."""
    _patch_fake_overlaps(monkeypatch)
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(_impl, "_DEVICE_ACTIVE_SMS", {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(
            L2_cache_size=24 * _MIB, multi_processor_count=48
        ),
    )

    seen_partial: list[int] = []
    seen_finalize: list[int] = []
    device = torch.device("cuda", 0)
    tokens, hidden_size = 1024, 4096
    state = _make_fake_mhc_state(
        operation="pre",
        max_tokens=tokens,
        hidden_size=hidden_size,
        device=device,
        backend="native",
        launchers={
            "partial": lambda **kw: seen_partial.append(int(kw["residual"].shape[0])),
            "finalize": lambda **kw: seen_finalize.append(int(kw["residual"].shape[0])),
        },
    )
    _invoke_fake_mhc(
        operation="pre",
        state=state,
        tokens=tokens,
        hidden_size=hidden_size,
        device=device,
    )
    assert seen_partial == [tokens]
    assert seen_finalize == [tokens]


def test_mhc_impl_disables_chunking_on_cross_chunk_overlap(monkeypatch):
    """Cross-chunk storage overlap disables L2 chunking even on 24 MiB L2 GPUs."""
    _patch_fake_overlaps(monkeypatch)
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(_impl, "_DEVICE_ACTIVE_SMS", {})
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(
            L2_cache_size=24 * _MIB, multi_processor_count=48
        ),
    )

    seen_partial: list[int] = []
    seen_finalize: list[int] = []
    device = torch.device("cuda", 0)
    tokens, hidden_size = 1024, 4096
    state = _make_fake_mhc_state(
        operation="pre",
        max_tokens=tokens,
        hidden_size=hidden_size,
        device=device,
        backend="tf32_fused",
        launchers={
            "partial": lambda **kw: seen_partial.append(int(kw["residual"].shape[0])),
            "finalize": lambda **kw: seen_finalize.append(int(kw["residual"].shape[0])),
        },
    )
    backing = _fake_cuda_empty(
        (tokens + 1, _impl.MHC_MULT, hidden_size),
        dtype=torch.bfloat16,
        device=device,
    )
    _invoke_fake_mhc(
        operation="pre",
        state=state,
        tokens=tokens,
        hidden_size=hidden_size,
        device=device,
        residual=backing[:tokens],
        residual_out=backing[1:],
    )
    assert seen_partial == [tokens]
    assert seen_finalize == [tokens]


@pytest.mark.parametrize("operation", ["pre", "post_pre"])
def test_mhc_impl_memoizes_l2_and_active_sms_across_repeated_launches(
    monkeypatch, operation: str
):
    """Repeated live mHC launches avoid per-call property and active-SM driver probes."""
    from b12x._lib.utils import device as device_utils

    _patch_fake_overlaps(monkeypatch)
    monkeypatch.setattr(_impl, "_DEVICE_L2_CACHE_BYTES", {})
    monkeypatch.setattr(_impl, "_DEVICE_ACTIVE_SMS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    prop_calls: list[int] = []
    sm_probe_calls: list[tuple[int, int | None]] = []
    current_stream = [100]

    def _props(ordinal: int):
        prop_calls.append(ordinal)
        return SimpleNamespace(L2_cache_size=24 * _MIB, multi_processor_count=48)

    def _fake_get_active_sm_count(dev, **kwargs):
        ordinal = int(torch.device(dev).index)
        sm_probe_calls.append((ordinal, current_stream[0]))
        base_sms = 48 if current_stream[0] == 100 else 32
        limit = device_utils.active_sm_count_limit(ordinal)
        return min(base_sms, limit) if limit is not None else base_sms

    _fake_get_active_sm_count.__module__ = device_utils.__name__

    monkeypatch.setattr(torch.cuda, "get_device_properties", _props)
    monkeypatch.setattr(_impl, "_TORCH_GET_DEVICE_PROPERTIES", _props)
    monkeypatch.setattr(
        _impl, "_current_raw_stream_no_init", lambda ordinal: current_stream[0]
    )
    monkeypatch.setattr(device_utils, "get_active_sm_count", _fake_get_active_sm_count)

    partial_chunks: list[int] = []
    finalize_chunks: list[int] = []
    device = torch.device("cuda", 0)
    tokens, hidden_size = 1024, 4096
    state = _make_fake_mhc_state(
        operation=operation,
        max_tokens=tokens,
        hidden_size=hidden_size,
        device=device,
        k_splits=8,
        launchers={
            "partial": lambda **kw: partial_chunks.append(int(kw["residual"].shape[0])),
            "finalize": lambda **kw: finalize_chunks.append(
                int(kw["residual"].shape[0])
            ),
        },
    )

    def _run_once():
        partial_chunks.clear()
        finalize_chunks.clear()
        _invoke_fake_mhc(
            operation=operation,
            state=state,
            tokens=tokens,
            hidden_size=hidden_size,
            device=device,
        )

    # First launch probes once; second launch on same stream hits both L2 and active-SM caches.
    _run_once()
    assert partial_chunks == [384, 384, 256]
    assert finalize_chunks == [384, 384, 256]
    assert prop_calls == [0]
    assert sm_probe_calls == [(0, 100)]

    _run_once()
    assert partial_chunks == [384, 384, 256]
    assert finalize_chunks == [384, 384, 256]
    assert prop_calls == [0]
    assert sm_probe_calls == [(0, 100)]

    # Entering limit_active_sm_count(40) switches cache key cleanly and caches repeated calls.
    with device_utils.limit_active_sm_count(40, device=device):
        _run_once()
        assert partial_chunks == [320, 320, 320, 64]
        assert sm_probe_calls == [(0, 100), (0, 100)]
        _run_once()
        assert partial_chunks == [320, 320, 320, 64]
        assert sm_probe_calls == [(0, 100), (0, 100)]

    # Exiting limit_active_sm_count returns to the cached (0, 100, None) entry without re-probing.
    _run_once()
    assert partial_chunks == [384, 384, 256]
    assert sm_probe_calls == [(0, 100), (0, 100)]

    # Switching streams (e.g. a 32-SM Green Context stream) probes once and caches per stream.
    current_stream[0] = 200
    _run_once()
    assert partial_chunks == [256, 256, 256, 256]
    assert sm_probe_calls == [(0, 100), (0, 100), (0, 200)]
    _run_once()
    assert partial_chunks == [256, 256, 256, 256]
    assert sm_probe_calls == [(0, 100), (0, 100), (0, 200)]
    assert prop_calls == [0]


@pytest.mark.parametrize("operation", ["pre", "post_pre"])
@pytest.mark.parametrize(
    ("hidden_size", "tokens", "sm_limit", "k_splits_override"),
    [
        (4096, 1024, None, None),
        (4096, 1408, None, None),
        (4096, 2048, None, None),
        (4096, 1024, None, 4),
        (4096, 1024, None, 6),
        (5120, 1024, None, None),
        (5120, 2048, None, None),
        (7168, 1024, None, None),
        (4096, 1024, 40, None),
        (5120, 768, 40, None),
    ],
)
@torch.no_grad()
def test_mhc_l2_scaled_chunking_gpu_parity_and_cuda_graph_replay(
    monkeypatch,
    operation: str,
    hidden_size: int,
    tokens: int,
    sm_limit: int | None,
    k_splits_override: int | None,
):
    """Default hardware-L2-scaled chunking is bit-exact against legacy chunking under CUDAGraph."""
    device = require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count

    with limit_active_sm_count(sm_limit, device=device):
        residual, x, fn, scale, bias = make_inputs(
            tokens=tokens, hidden_size=hidden_size, seed=7100 + tokens, device=device
        )
        norm_weight = torch.randn(hidden_size, device=device, dtype=torch.bfloat16)
        options = dict(
            rms_eps=1e-5,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_weight=norm_weight,
            norm_eps=1e-5,
        )
        prev_post = prev_comb = None
        if operation == "post_pre":
            _, prev_post, prev_comb = pre_reference(
                residual, fn, scale, bias, rms_eps=1e-5, hc_eps=1e-6, sinkhorn_iters=20
            )
            prev_post = prev_post.contiguous()
            prev_comb = prev_comb.contiguous()

        caps = mhc.Caps(device=device, max_tokens=tokens, hidden_size=hidden_size)
        inv = FrozenMapping(
            dict(
                operation=operation,
                output_mode="provided",
                expanded_residual=(operation == "pre"),
                has_norm_weight=True,
                norm_weight_dtype="bfloat16",
                has_fn_bf16=False,
                lagged_mix=False,
                rms_eps=1e-5,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=1e-5,
            )
        )
        base_plan = mhc.plan(caps, invocation=inv)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            if k_splits_override is not None:
                default_cfg = TUNING.default_config(
                    base_plan.query, session.device.identity
                )
                override_cfg = replace(
                    default_cfg, projection_k_splits=k_splits_override
                )
                plan = mhc.plan(caps, invocation=inv, override=override_cfg)
            else:
                plan = base_plan
            session.prepare(
                (
                    plan.request(
                        name=f"mhc-{operation}",
                        prepare_call=lambda st: PreparedCall(run=lambda: None),
                    ),
                )
            )
            state = require_prepared(plan, "norm.mhc")
            assert state.config.backend == "tf32_fused"
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

            def _make_binding():
                out = torch.full_like(residual, float("nan"))
                y = torch.full(
                    (tokens, hidden_size),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=device,
                )
                post = torch.full((tokens, 4), float("nan"), device=device)
                comb = torch.full((tokens, 4, 4), float("nan"), device=device)
                return mhc.bind(
                    plan,
                    scratch=scratch,
                    tokens=tokens,
                    out=out,
                    y=y,
                    post=post,
                    comb=comb,
                )

            # Unmocked default path captured in a CUDAGraph and replayed over NaN-prefilled buffers.
            default_binding = _make_binding()

            def _run_default():
                if operation == "pre":
                    _impl._b12x_mhc_pre_impl(
                        residual,
                        fn,
                        scale,
                        bias,
                        **options,
                        binding=default_binding,
                        _state=state,
                    )
                else:
                    _impl._b12x_mhc_post_pre_impl(
                        x,
                        residual,
                        prev_post,
                        prev_comb,
                        fn,
                        scale,
                        bias,
                        **options,
                        binding=default_binding,
                        _state=state,
                    )

            _run_default()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _run_default()
            torch.cuda.synchronize()

            default_binding.out.fill_(float("nan"))
            default_binding.y.fill_(float("nan"))
            default_binding.post_buffer.fill_(float("nan"))
            default_binding.comb_buffer.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()

            # Compare against legacy 128 MiB chunking (reference branch patched only here).
            legacy_binding = _make_binding()
            legacy_chunk = _impl._fused_l2_chunk_tokens(hidden_size, device=None)
            with monkeypatch.context() as mp:
                mp.setattr(
                    _impl,
                    "_fused_l2_chunk_tokens",
                    lambda h, **kw: legacy_chunk,
                )
                if operation == "pre":
                    _impl._b12x_mhc_pre_impl(
                        residual,
                        fn,
                        scale,
                        bias,
                        **options,
                        binding=legacy_binding,
                        _state=state,
                    )
                else:
                    _impl._b12x_mhc_post_pre_impl(
                        x,
                        residual,
                        prev_post,
                        prev_comb,
                        fn,
                        scale,
                        bias,
                        **options,
                        binding=legacy_binding,
                        _state=state,
                    )
            torch.cuda.synchronize()

            assert torch.equal(default_binding.out, legacy_binding.out)
            assert torch.equal(default_binding.y, legacy_binding.y)
            assert torch.equal(default_binding.post_buffer, legacy_binding.post_buffer)
            assert torch.equal(default_binding.comb_buffer, legacy_binding.comb_buffer)
            assert torch.isfinite(default_binding.out).all()
            assert torch.isfinite(default_binding.y).all()
            assert torch.isfinite(default_binding.post_buffer).all()
            assert torch.isfinite(default_binding.comb_buffer).all()


@torch.no_grad()
def test_resolve_device_active_sms_memoizes_live_streams_and_sm_limits_gpu():
    """Live GPU active-SM resolution caches per (ordinal, stream, sm_limit)."""
    device = require_b12x()
    from b12x._lib.utils import device as device_utils

    _impl._DEVICE_ACTIVE_SMS.clear()
    physical_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    assert _impl._resolve_device_active_sms(device) == physical_sms
    cache_size_after_first = len(_impl._DEVICE_ACTIVE_SMS)
    assert cache_size_after_first == 1
    assert _impl._resolve_device_active_sms(device) == physical_sms
    assert len(_impl._DEVICE_ACTIVE_SMS) == cache_size_after_first

    if physical_sms > 40:
        with device_utils.limit_active_sm_count(40, device=device):
            assert _impl._resolve_device_active_sms(device) == 40
            assert len(_impl._DEVICE_ACTIVE_SMS) == cache_size_after_first + 1
        assert _impl._resolve_device_active_sms(device) == physical_sms

    side_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(side_stream):
        assert _impl._resolve_device_active_sms(device) == physical_sms
    assert len(_impl._DEVICE_ACTIVE_SMS) >= cache_size_after_first + 1
