"""Contract, validation, parity, two-pass, and CUDA-graph tests for W4A8 direct-pool tiny decode."""

from __future__ import annotations

from contextlib import contextmanager
import math
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey, program_keys
from b12x._lib.program_cache import PreparationProgramCache
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackend,
    tiny_decode_max_tokens,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    get_compiled_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)
from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
    MoETinyDecodeDirectPoolBackend,
    MoETinyDecodeDirectPoolPhase1,
    MoETinyDecodeDirectPoolPhase2,
    W4a8TinyDecodeDirectPoolBundle,
    compile_w4a8_tiny_decode_direct_pool,
    launch_w4a8_tiny_decode_direct_pool,
    w4a8_tiny_decode_direct_pool_max_tokens,
    w4a8_tiny_decode_direct_pool_payload_nbytes,
    w4a8_tiny_decode_direct_pool_scratch_nbytes,
    w4a8_tiny_decode_direct_pool_supported,
)
from b12x.moe.fused_moe import _impl
from b12x.moe.fused_moe._preparation import (
    W4a8TinyDecodeDirectPoolInvocation,
    _W4a8TinyDecodeDirectPoolState,
    _w4a8_tiny_decode_direct_pool_pdl_key,
    compile_w4a8_tiny_decode_direct_pool_plan,
    plan_w4a8_tiny_decode_direct_pool,
)
from b12x.moe.fused_moe._tuning import (
    W4A8_TINY_DECODE_DIRECT_POOL_TUNING,
    MoeW4a8TinyDecodeDirectPoolQuery,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall


def _has_sm120_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12


_REQUIRE_SM120 = pytest.mark.skipif(
    not _has_sm120_cuda(),
    reason="requires SM120+ CUDA GPU",
)


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _make_dummy_compiled_bundle(
    *,
    max_tokens: int = 4,
    k: int = 512,
    inter: int = 128,
    top_k: int = 2,
    num_experts: int = 4,
    ids_dtype: torch.dtype = torch.int32,
    activation: str = "silu",
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    fc1_tag: str | None = None,
    fc2_tag: str | None = None,
) -> W4a8TinyDecodeDirectPoolBundle:
    fc1 = SimpleNamespace(
        name="fc1",
        __b12x_programs__=(ProgramKey("cutedsl", "dummy-fc1", "fc1"),),
    )
    fc2 = SimpleNamespace(
        name="fc2",
        __b12x_programs__=(ProgramKey("cutedsl", "dummy-fc2", "fc2"),),
    )
    tag_compiled_w4a8_weight_pack(fc1, weight_pack if fc1_tag is None else fc1_tag)
    tag_compiled_w4a8_weight_pack(fc2, weight_pack if fc2_tag is None else fc2_tag)
    w13_bytes, w2_bytes, sfb13_bytes, sfb2_bytes = (
        w4a8_tiny_decode_direct_pool_payload_nbytes(k, inter, activation)
    )
    inter_nbytes = w4a8_tiny_decode_direct_pool_scratch_nbytes(
        max_tokens, inter, top_k, activation
    )
    return W4a8TinyDecodeDirectPoolBundle(
        fc1=fc1,
        fc2=fc2,
        max_tokens=max_tokens,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=ids_dtype,
        activation=activation,
        weight_pack=weight_pack,
        inter_nbytes=inter_nbytes,
        w13_bytes=w13_bytes,
        w2_bytes=w2_bytes,
        sfb13_bytes=sfb13_bytes,
        sfb2_bytes=sfb2_bytes,
    )


def _slab_layout_for(
    k: int = 512, inter: int = 128, activation: str = "silu"
) -> tuple[int, int, int, int, int]:
    w13_bytes, w2_bytes, sfb13_bytes, sfb2_bytes = (
        w4a8_tiny_decode_direct_pool_payload_nbytes(k, inter, activation)
    )
    off_w1 = 0
    off_w2 = _align_up(off_w1 + w13_bytes, 16)
    off_w1s = _align_up(off_w2 + w2_bytes, 16)
    off_w2s = _align_up(off_w1s + sfb13_bytes, 16)
    slab_bytes = _align_up(off_w2s + sfb2_bytes, 16)
    return slab_bytes, off_w1, off_w2, off_w1s, off_w2s


def _make_cpu_launch_kwargs(
    *,
    m: int = 2,
    max_tokens: int = 4,
    k: int = 512,
    inter: int = 128,
    top_k: int = 2,
    num_experts: int = 4,
    ids_dtype: torch.dtype = torch.int32,
    activation: str = "silu",
):
    inter_nbytes = w4a8_tiny_decode_direct_pool_scratch_nbytes(
        max_tokens, inter, top_k, activation
    )
    slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _slab_layout_for(
        k, inter, activation
    )
    return dict(
        x=torch.zeros((m, k), dtype=torch.bfloat16),
        device_pool=torch.zeros((slab_bytes * 2,), dtype=torch.uint8),
        active_count=torch.tensor([num_experts], dtype=torch.int32),
        gather_src_slots=torch.arange(num_experts, dtype=torch.int32),
        wait_comp_slots=torch.full((num_experts,), -1, dtype=torch.int32),
        scratch=torch.zeros((max(inter_nbytes, 16),), dtype=torch.uint8),
        topk_ids=torch.zeros((m, top_k), dtype=ids_dtype),
        topk_weights=torch.ones((m, top_k), dtype=torch.float32),
        out=torch.zeros((m, k), dtype=torch.bfloat16),
        slab_bytes=slab_bytes,
        off_w1=off_w1,
        off_w2=off_w2,
        off_w1s=off_w1s,
        off_w2s=off_w2s,
    )


def _misaligned_tensor(
    numel: int, dtype: torch.dtype, byte_offset: int
) -> torch.Tensor:
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    assert byte_offset % elem_bytes == 0
    elem_off = byte_offset // elem_bytes
    base = torch.zeros(numel + elem_off + 16, dtype=dtype)
    assert base.data_ptr() % 16 == 0
    return base[elem_off : elem_off + numel]


# ---------------------------------------------------------------------------
# CPU contract, defaults, preparation, and negative-validation tests
# ---------------------------------------------------------------------------


def test_public_exports_and_default_consistency():
    for symbol in (
        "W4a8TinyDecodeDirectPoolInvocation",
        "w4a8_tiny_decode_direct_pool_supported",
        "plan_w4a8_tiny_decode_direct_pool",
        "run_w4a8_tiny_decode_direct_pool",
        "prepared_w4a8_tiny_decode_direct_pool",
    ):
        assert hasattr(fused_moe, symbol), f"missing fused_moe.{symbol}"

    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=2,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
        num_experts=4,
    )
    query = inv.query()
    default_query = MoeW4a8TinyDecodeDirectPoolQuery(
        max_tokens=2,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
        num_experts=4,
    )
    assert inv.activation == "silu"
    assert inv.weight_pack == W4A8_DEFAULT_WEIGHT_PACK
    assert query == default_query
    assert query.activation == "silu"
    assert query.weight_pack == W4A8_DEFAULT_WEIGHT_PACK
    assert W4A8_TINY_DECODE_DIRECT_POOL_TUNING.query_schema_version >= 22
    assert W4A8_TINY_DECODE_DIRECT_POOL_TUNING.config_schema_version >= 22
    assert fused_moe.w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=2, top_k=2, num_experts=4
    )

    # weight_pack spellings normalize identically in Invocation.query()
    inv_upper = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=2,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
        num_experts=4,
        weight_pack="STANDARD",
    )
    inv_lower = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=2,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
        num_experts=4,
        weight_pack="standard",
    )
    assert inv_upper.query() == inv_lower.query()
    assert inv_upper.query().weight_pack == W4A8_WEIGHT_PACK_STANDARD


def test_supported_predicate_geometry_activations_and_errors():
    # SiLU defaults and limits
    assert w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=2, num_experts=4
    )
    assert w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=4, top_k=2, num_experts=384, swiglu_limit=10.0
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=5, top_k=2, num_experts=384
    )

    # clamped_relu2 dense vs sparse token bounds
    assert w4a8_tiny_decode_direct_pool_max_tokens("clamped_relu2", 64) == 4
    assert w4a8_tiny_decode_direct_pool_max_tokens("clamped_relu2", 256) == 16
    assert tiny_decode_max_tokens("clamped_relu2", 256) == 8
    assert tiny_decode_max_tokens("clamped_relu2", 256, sparse_max_tokens=16) == 16
    assert w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=16,
        top_k=8,
        num_experts=256,
        activation="clamped_relu2",
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        relu2_clamp_scale=12.0,
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=17,
        top_k=8,
        num_experts=256,
        activation="clamped_relu2",
        relu2_clamp_scale=12.0,
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=5,
        top_k=2,
        num_experts=64,
        activation="clamped_relu2",
        relu2_clamp_scale=12.0,
    )

    # FP16 overflow bound: relu2_clamp_scale must satisfy 0.0 < scale <= 200.0
    assert w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=1,
        top_k=2,
        num_experts=4,
        activation="clamped_relu2",
        relu2_clamp_scale=200.0,
    )
    for bad_scale in (200.1, 256.0, 0.0, -1.0, math.nan, math.inf, None):
        assert not w4a8_tiny_decode_direct_pool_supported(
            k=512,
            inter=128,
            m=1,
            top_k=2,
            num_experts=4,
            activation="clamped_relu2",
            relu2_clamp_scale=bad_scale,
        )

    # Geometry alignment & bounds
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=384, inter=128, m=1, top_k=2, num_experts=4
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=48, m=1, top_k=2, num_experts=4
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=0, top_k=2, num_experts=4
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=0, num_experts=4
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=2, num_experts=0
    )

    # Bool rejection and TypeError/ValueError safety (must return False, never raise)
    for bad_bool in (True, False):
        assert not w4a8_tiny_decode_direct_pool_supported(
            k=512, inter=128, m=1, top_k=2, num_experts=4, swiglu_limit=bad_bool
        )
        assert not w4a8_tiny_decode_direct_pool_supported(
            k=512,
            inter=128,
            m=1,
            top_k=2,
            num_experts=4,
            activation="clamped_relu2",
            relu2_clamp_scale=bad_bool,
        )
        assert not w4a8_tiny_decode_direct_pool_supported(
            k=512, inter=128, m=bad_bool, top_k=2, num_experts=4
        )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=1,
        top_k=2,
        num_experts=4,
        weight_pack=123,  # type: ignore[arg-type]
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=2, num_experts=4, weight_pack="bogus"
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=1,
        top_k=2,
        num_experts=4,
        swiglu_limit="10.0",  # type: ignore[arg-type]
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=2, num_experts=4, swiglu_limit=math.nan
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=2, num_experts=4, swiglu_limit=math.inf
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512, inter=128, m=1, top_k=2, num_experts=4, swiglu_limit=0.0
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=1,
        top_k=2,
        num_experts=4,
        activation="clamped_relu2",
        relu2_clamp_scale="12.0",  # type: ignore[arg-type]
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=1,
        top_k=2,
        num_experts=4,
        activation="clamped_relu2",
        swiglu_limit=10.0,
        relu2_clamp_scale=12.0,
    )
    assert not w4a8_tiny_decode_direct_pool_supported(
        k=512,
        inter=128,
        m=1,
        top_k=2,
        num_experts=4,
        activation="silu",
        relu2_clamp_scale=12.0,
    )


def test_backend_inheritance_max_tokens_and_ctor_contract():
    # Direct-pool inherits configure() from MoETinyDecodeKernelBackend and overrides _max_tokens.
    assert (
        MoETinyDecodeDirectPoolBackend.configure is MoETinyDecodeKernelBackend.configure
    )
    dp_p1 = MoETinyDecodeDirectPoolPhase1(activation="clamped_relu2")
    dp_p1.configure(16, 512, 128, 8, 256)
    assert dp_p1._c["m"] == 16
    assert dp_p1._c["rt"] == 128

    base_p1 = MoETinyDecodeKernelBackend(
        activation="clamped_relu2", compile_time_phase=1
    )
    with pytest.raises(ValueError, match="1 <= m <= 8"):
        base_p1.configure(16, 512, 128, 8, 256)
    base_p1.configure(4, 512, 128, 8, 256)
    dp_p1_m4 = MoETinyDecodeDirectPoolPhase1(activation="clamped_relu2")
    dp_p1_m4.configure(4, 512, 128, 8, 256)
    assert dp_p1_m4.__cache_key__ != base_p1.__cache_key__

    # Dead w13_layout ctor parameter must stay removed.
    with pytest.raises(TypeError):
        MoETinyDecodeDirectPoolPhase1(w13_layout="w31")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        MoETinyDecodeDirectPoolPhase2(w13_layout="w31")  # type: ignore[call-arg]

    # Bool swiglu_limit rejected in Phase2 ctor.
    with pytest.raises(TypeError, match="swiglu_limit"):
        MoETinyDecodeDirectPoolPhase2(swiglu_limit=True)  # type: ignore[arg-type]


def test_plan_and_query_validation():
    with pytest.raises(TypeError):
        plan_w4a8_tiny_decode_direct_pool("not-an-invocation")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="swiglu_limit"):
        W4a8TinyDecodeDirectPoolInvocation(
            max_tokens=1,
            hidden_size=512,
            intermediate_size=128,
            top_k=2,
            num_experts=4,
            swiglu_limit=True,  # type: ignore[arg-type]
        ).query()

    with pytest.raises(TypeError, match="relu2_clamp_scale"):
        W4a8TinyDecodeDirectPoolInvocation(
            max_tokens=1,
            hidden_size=512,
            intermediate_size=128,
            top_k=2,
            num_experts=4,
            activation="clamped_relu2",
            relu2_clamp_scale=True,  # type: ignore[arg-type]
        ).query()

    with pytest.raises(ValueError, match="unsupported W4A8 tiny decode direct-pool"):
        plan_w4a8_tiny_decode_direct_pool(
            W4a8TinyDecodeDirectPoolInvocation(
                max_tokens=1,
                hidden_size=512,
                intermediate_size=128,
                top_k=2,
                num_experts=4,
                activation="clamped_relu2",
                relu2_clamp_scale=256.0,
            )
        )

    plan_silu = plan_w4a8_tiny_decode_direct_pool(
        W4a8TinyDecodeDirectPoolInvocation(
            max_tokens=4,
            hidden_size=512,
            intermediate_size=128,
            top_k=2,
            num_experts=4,
        )
    )
    reqs = plan_silu.memory_requirements()
    assert len(reqs.scratch) == 1
    assert reqs.scratch[0].nbytes == 4 * 2 * (2 * 128) * 4

    plan_relu2 = plan_w4a8_tiny_decode_direct_pool(
        W4a8TinyDecodeDirectPoolInvocation(
            max_tokens=16,
            hidden_size=512,
            intermediate_size=128,
            top_k=8,
            num_experts=256,
            activation="clamped_relu2",
            relu2_clamp_scale=12.0,
        )
    )
    assert plan_relu2.memory_requirements().scratch[0].nbytes == 16 * 8 * 128 * 4

    sm90 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(9, 0),
        sm_count=132,
        product_name="H100",
    )
    with pytest.raises(ValueError, match="SM120"):
        W4A8_TINY_DECODE_DIRECT_POOL_TUNING.validate_query(plan_silu.query, sm90)


def test_program_cache_pdl_context_key_tracks_env(monkeypatch):
    import b12x._lib.utils.pdl as pdl_mod
    import b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool as dp_mod

    assert (
        compile_w4a8_tiny_decode_direct_pool_plan._context_key
        is _w4a8_tiny_decode_direct_pool_pdl_key
    )
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev=None: 120)

    inv_auto = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=2,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
        num_experts=4,
        use_pdl=None,
    )
    payload_auto = W4A8_TINY_DECODE_DIRECT_POOL_TUNING.encode_query(inv_auto.query())

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert _w4a8_tiny_decode_direct_pool_pdl_key(payload_auto, 0) is True
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert _w4a8_tiny_decode_direct_pool_pdl_key(payload_auto, 0) is False

    # Explicit use_pdl overrides env toggle.
    payload_true = dict(payload_auto, use_pdl=True)
    payload_false = dict(payload_auto, use_pdl=False)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert _w4a8_tiny_decode_direct_pool_pdl_key(payload_true, 0) is True
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert _w4a8_tiny_decode_direct_pool_pdl_key(payload_false, 0) is False

    # Inside PreparationProgramCache, flipping B12X_SM120_CONSUMER_PDL must not return a stale bundle.
    seen_pdl = []

    def fake_compile(**kwargs):
        resolved = pdl_mod.sm120_consumer_pdl_enabled(
            kwargs["device_ordinal"], default=True
        )
        seen_pdl.append(resolved)
        return _make_dummy_compiled_bundle(
            max_tokens=kwargs["m"],
            k=kwargs["k"],
            inter=kwargs["inter"],
            top_k=kwargs["top_k"],
            num_experts=kwargs["num_experts"],
        )

    monkeypatch.setattr(dp_mod, "compile_w4a8_tiny_decode_direct_pool", fake_compile)
    with PreparationProgramCache().activate():
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        b1 = compile_w4a8_tiny_decode_direct_pool_plan(payload_auto, 0)
        b1_again = compile_w4a8_tiny_decode_direct_pool_plan(payload_auto, 0)
        assert b1_again is b1
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        b2 = compile_w4a8_tiny_decode_direct_pool_plan(payload_auto, 0)
        assert b2 is not b1
    assert seen_pdl == [True, False]


@pytest.mark.parametrize(
    "ids_dtype,expected_align",
    [(torch.int32, 4), (torch.int64, 8)],
)
def test_compile_device_scoping_alignments_version_and_tags(
    monkeypatch, ids_dtype, expected_align
):
    import b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool as mod

    seen_devices = []
    seen_calls = []

    @contextmanager
    def fake_cuda_device(dev):
        seen_devices.append(dev)
        yield

    def fake_compile(kernel, *args, compile_spec=None):
        seen_calls.append((kernel, args, compile_spec))
        return SimpleNamespace(
            phase=kernel.compile_time_phase,
            __b12x_programs__=(
                ProgramKey("cutedsl", f"p{kernel.compile_time_phase}", "dp"),
            ),
        )

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord=None: 120)
    monkeypatch.setattr(mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: "fake-stream")
    monkeypatch.setattr(
        mod, "sm120_consumer_pdl_enabled", lambda dev, default=True: False
    )

    bundle = compile_w4a8_tiny_decode_direct_pool(
        m=2,
        k=512,
        inter=128,
        top_k=2,
        num_experts=4,
        ids_dtype=ids_dtype,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        device_ordinal=3,
    )

    assert isinstance(bundle, W4a8TinyDecodeDirectPoolBundle)
    fc1, fc2 = bundle
    assert len(bundle) == 2
    assert bundle[0] is fc1 and bundle[1] is fc2
    assert bundle.fc1 is fc1 and bundle.fc2 is fc2
    assert bundle.__b12x_dependencies__ == (fc1, fc2)
    assert len(program_keys(bundle)) == 2
    assert bundle.max_tokens == 2
    assert bundle.k == 512
    assert bundle.inter == 128
    assert bundle.top_k == 2
    assert bundle.num_experts == 4
    assert bundle.ids_dtype == ids_dtype
    assert bundle.activation == "silu"
    assert bundle.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    assert bundle.inter_nbytes == w4a8_tiny_decode_direct_pool_scratch_nbytes(
        2, 128, 2, "silu"
    )
    assert (
        bundle.w13_bytes,
        bundle.w2_bytes,
        bundle.sfb13_bytes,
        bundle.sfb2_bytes,
    ) == w4a8_tiny_decode_direct_pool_payload_nbytes(512, 128, "silu")

    assert seen_devices == [3]
    assert len(seen_calls) == 2
    assert get_compiled_w4a8_weight_pack(fc1) == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    assert get_compiled_w4a8_weight_pack(fc2) == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    for _kernel, args, spec in seen_calls:
        # args: x, pool, ac, slots, wcs, inter, tid, tw, out, slab, off_w, off_s, fm, slot_limit, runtime_rt, stream
        assert len(args) == 16
        assert args[6]._assumed_align == expected_align
        assert args[8]._assumed_align == 4
        assert spec.kernel_id == "integration.tp_moe.w4a8_tiny_decode_dp"
        assert spec.version == 2

    with pytest.raises(TypeError, match="ids_dtype"):
        compile_w4a8_tiny_decode_direct_pool(
            m=2,
            k=512,
            inter=128,
            top_k=2,
            num_experts=4,
            ids_dtype=torch.int16,
        )

    # Overflowing relu2_clamp_scale rejected even on direct compile path.
    with pytest.raises(ValueError, match="unsupported W4A8 tiny decode direct-pool"):
        compile_w4a8_tiny_decode_direct_pool(
            m=2,
            k=512,
            inter=128,
            top_k=2,
            num_experts=4,
            activation="clamped_relu2",
            relu2_clamp_scale=256.0,
        )

    # Direct SM120+ guard rejects SM < 120 up front.
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord=None: 90)
    with pytest.raises(ValueError, match="SM120"):
        compile_w4a8_tiny_decode_direct_pool(
            m=2,
            k=512,
            inter=128,
            top_k=2,
            num_experts=4,
            ids_dtype=ids_dtype,
        )


def test_launch_validation_and_m0_early_return():
    bundle = _make_dummy_compiled_bundle(
        max_tokens=4, k=512, inter=128, top_k=2, num_experts=4, ids_dtype=torch.int32
    )

    # Non-bundle rejected unconditionally
    kw0 = _make_cpu_launch_kwargs(m=0, max_tokens=4)
    with pytest.raises(TypeError, match="W4a8TinyDecodeDirectPoolBundle"):
        launch_w4a8_tiny_decode_direct_pool((bundle.fc1, bundle.fc2), **kw0)  # type: ignore[arg-type]

    # m == 0 returns cleanly on CPU after validation without launching kernels.
    ret = launch_w4a8_tiny_decode_direct_pool(bundle, **kw0)
    assert ret is kw0["out"]

    # m > 0 on CPU is rejected by CUDA requirement.
    kw = _make_cpu_launch_kwargs(m=2, max_tokens=4)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **kw)

    # Blocker 1 regressions: unconditional bundle geometry validation blocks OOB and silent route drops.
    # 1) OOB exploit: (m=2, top_k=4) against compiled (max_tokens=4, top_k=2)
    oob_kw = dict(
        kw,
        topk_ids=torch.zeros((2, 4), dtype=torch.int32),
        topk_weights=torch.ones((2, 4), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="topk_ids numel"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **oob_kw)

    # 2) Silent route drop: (m=4, top_k=8) against compiled (max_tokens=4, top_k=2)
    drop_kw = _make_cpu_launch_kwargs(m=4, max_tokens=4, top_k=2)
    drop_kw["topk_ids"] = torch.zeros((4, 8), dtype=torch.int32)
    drop_kw["topk_weights"] = torch.ones((4, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="topk_ids numel"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **drop_kw)

    # 3) m > compiled.max_tokens rejected unconditionally
    over_m_kw = _make_cpu_launch_kwargs(m=5, max_tokens=4, top_k=2)
    with pytest.raises(ValueError, match="max_tokens"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **over_m_kw)

    # 4) Mismatched k rejected unconditionally
    wrong_k_kw = dict(
        kw,
        x=torch.zeros((2, 256), dtype=torch.bfloat16),
        out=torch.zeros((2, 256), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="hidden_size"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **wrong_k_kw)

    # 5) Mismatched topk_ids dtype rejected unconditionally
    wrong_ids_dtype_kw = dict(kw, topk_ids=torch.zeros((2, 2), dtype=torch.int64))
    with pytest.raises(TypeError, match="topk_ids dtype"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **wrong_ids_dtype_kw)

    # Should Fix 2 regressions: device_pool.nbytes, slab_bytes, and off_w*/off_*s extents
    empty_pool_kw = dict(kw, device_pool=torch.empty((0,), dtype=torch.uint8))
    with pytest.raises(ValueError, match="device_pool requires at least"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **empty_pool_kw)

    small_pool_kw = dict(
        kw, device_pool=torch.zeros((kw["slab_bytes"] - 16,), dtype=torch.uint8)
    )
    with pytest.raises(ValueError, match="device_pool requires at least"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **small_pool_kw)

    small_slab_kw = dict(kw, slab_bytes=16)
    with pytest.raises(ValueError, match="exceeds slab_bytes"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **small_slab_kw)

    for sec_field, payload_sz in (
        ("off_w1", bundle.w13_bytes),
        ("off_w2", bundle.w2_bytes),
        ("off_w1s", bundle.sfb13_bytes),
        ("off_w2s", bundle.sfb2_bytes),
    ):
        bad_off = kw["slab_bytes"] - payload_sz + 16
        bad_off_kw = dict(kw, **{sec_field: bad_off})
        with pytest.raises(
            ValueError, match=f"{sec_field} section .* exceeds slab_bytes"
        ):
            launch_w4a8_tiny_decode_direct_pool(bundle, **bad_off_kw)

    # filter_mode validation
    for bad_fm in (-1, 3, True, False, "0"):
        with pytest.raises(ValueError, match="filter_mode"):
            launch_w4a8_tiny_decode_direct_pool(
                bundle,
                filter_mode=bad_fm,
                **kw,  # type: ignore[arg-type]
            )

    # Slab/offset integer validation
    for field, bad_val, exc in (
        ("slab_bytes", 0, ValueError),
        ("slab_bytes", -16, ValueError),
        ("slab_bytes", 24, ValueError),
        ("slab_bytes", True, TypeError),
        ("off_w1", -16, ValueError),
        ("off_w1", 8, ValueError),
        ("off_w2", 8, ValueError),
        ("off_w1s", -4, ValueError),
        ("off_w1s", 2, ValueError),
        ("off_w2s", 2, ValueError),
        ("off_w1", False, TypeError),
    ):
        bad_kw = dict(kw)
        bad_kw[field] = bad_val
        with pytest.raises(exc):
            launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # Shape validation
    bad_kw = dict(kw, x=torch.zeros((512,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="2D x"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(kw, out=torch.zeros((1, 512), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="output shape"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(kw, topk_weights=torch.ones((2, 3), dtype=torch.float32))
    with pytest.raises(ValueError, match="topk_weights numel"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(kw, active_count=torch.empty((0,), dtype=torch.int32))
    with pytest.raises(ValueError, match="active_count must be nonempty"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # Dtype validation
    for field, bad_t, match in (
        ("x", torch.zeros((2, 512), dtype=torch.float16), "bfloat16 x"),
        ("out", torch.zeros((2, 512), dtype=torch.float16), "bfloat16 output"),
        ("topk_ids", torch.zeros((2, 2), dtype=torch.int16), "topk_ids dtype"),
        (
            "topk_weights",
            torch.ones((2, 2), dtype=torch.float16),
            "float32 topk_weights",
        ),
        ("active_count", torch.ones((1,), dtype=torch.int64), "int32 active_count"),
        (
            "gather_src_slots",
            torch.ones((4,), dtype=torch.int64),
            "int32 gather_src_slots",
        ),
        (
            "wait_comp_slots",
            torch.ones((4,), dtype=torch.int64),
            "int32 wait_comp_slots",
        ),
    ):
        bad_kw = dict(kw)
        bad_kw[field] = bad_t
        with pytest.raises(TypeError, match=match):
            launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # Contiguity validation
    bad_kw = dict(kw, x=torch.zeros((512, 2), dtype=torch.bfloat16).t())
    with pytest.raises(ValueError, match="contiguous x"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(
        kw, scratch=torch.zeros((bundle.inter_nbytes, 2), dtype=torch.uint8)[:, 0]
    )
    with pytest.raises(ValueError, match="contiguous scratch"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # Alignment validation
    bad_kw = dict(kw, x=_misaligned_tensor(2 * 512, torch.bfloat16, 2).view(2, 512))
    with pytest.raises(ValueError, match="16-byte aligned x"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(kw, out=_misaligned_tensor(2 * 512, torch.bfloat16, 2).view(2, 512))
    with pytest.raises(ValueError, match="4-byte aligned out"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(
        kw, device_pool=_misaligned_tensor(kw["slab_bytes"] * 2, torch.uint8, 4)
    )
    with pytest.raises(ValueError, match="16-byte aligned device_pool"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    bad_kw = dict(kw, scratch=_misaligned_tensor(bundle.inter_nbytes, torch.uint8, 4))
    with pytest.raises(ValueError, match="16-byte aligned scratch"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # Scratch size validation
    bad_kw = dict(
        kw, scratch=torch.zeros((bundle.inter_nbytes - 16,), dtype=torch.uint8)
    )
    with pytest.raises(ValueError, match="scratch requires"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # 2D scratch tensor passes validation (m == 0 verifies clean path)
    kw0_2d = _make_cpu_launch_kwargs(m=0, max_tokens=4)
    kw0_2d["scratch"] = torch.zeros((4, bundle.inter_nbytes // 4), dtype=torch.uint8)
    assert launch_w4a8_tiny_decode_direct_pool(bundle, **kw0_2d) is kw0_2d["out"]

    # Device equality validation (meta vs cpu)
    bad_kw = dict(
        kw,
        device_pool=torch.empty(
            (kw["slab_bytes"] * 2,), dtype=torch.uint8, device="meta"
        ),
    )
    with pytest.raises(ValueError, match="requires device_pool on"):
        launch_w4a8_tiny_decode_direct_pool(bundle, **bad_kw)

    # Weight pack tag mismatch validation
    bad_pack_bundle = _make_dummy_compiled_bundle(
        max_tokens=4,
        k=512,
        inter=128,
        top_k=2,
        num_experts=4,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        fc1_tag=W4A8_WEIGHT_PACK_STANDARD,
    )
    with pytest.raises(ValueError, match="weight_pack"):
        launch_w4a8_tiny_decode_direct_pool(bad_pack_bundle, **kw0)


def test_prepared_state_and_run_api_plumbing(monkeypatch):
    import b12x.moe.fused_moe.api as fused_moe_api

    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=4,
        hidden_size=512,
        intermediate_size=128,
        top_k=2,
        num_experts=4,
    )
    plan = plan_w4a8_tiny_decode_direct_pool(inv)
    bundle = _make_dummy_compiled_bundle(
        max_tokens=4,
        k=512,
        inter=128,
        top_k=2,
        num_experts=4,
        weight_pack=W4A8_DEFAULT_WEIGHT_PACK,
    )
    state = _W4a8TinyDecodeDirectPoolState(
        query=inv.query(),
        compiled=bundle,
        device=torch.device("cpu"),
    )
    kw0 = _make_cpu_launch_kwargs(m=0, max_tokens=4)
    run_kw0 = dict(
        a=kw0["x"],
        local_ids=kw0["topk_ids"],
        local_weights=kw0["topk_weights"],
        device_pool=kw0["device_pool"],
        active_count=kw0["active_count"],
        gather_src_slots=kw0["gather_src_slots"],
        wait_comp_slots=kw0["wait_comp_slots"],
        scratch=torch.zeros((bundle.inter_nbytes,), dtype=torch.uint8),
        output=kw0["out"],
        slab_bytes=kw0["slab_bytes"],
        off_w1=kw0["off_w1"],
        off_w2=kw0["off_w2"],
        off_w1s=kw0["off_w1s"],
        off_w2s=kw0["off_w2s"],
    )
    assert state.run(**run_kw0) is run_kw0["output"]

    # Non-Plan rejected by run_w4a8_tiny_decode_direct_pool via require_prepared.
    with pytest.raises(TypeError, match="requires a Plan"):
        fused_moe.run_w4a8_tiny_decode_direct_pool("not-a-plan", **run_kw0)  # type: ignore[arg-type]

    # run_w4a8_tiny_decode_direct_pool resolves prepared state and delegates to state.run.
    seen_req = []

    def fake_require_prepared(p, component_id, device=None):
        seen_req.append((p, component_id, device))
        return state

    monkeypatch.setattr(fused_moe_api, "require_prepared", fake_require_prepared)
    assert (
        fused_moe.run_w4a8_tiny_decode_direct_pool(plan, **run_kw0) is run_kw0["output"]
    )
    assert seen_req == [(plan, "moe.w4a8_tiny_decode_direct_pool", run_kw0["a"].device)]

    # State forwards max_tokens / filter_mode / slab extent checks.
    bad_fm_kw = dict(run_kw0, filter_mode=True)
    with pytest.raises(ValueError, match="filter_mode"):
        state.run(**bad_fm_kw)  # type: ignore[arg-type]

    too_many_tokens = dict(
        run_kw0,
        a=torch.zeros((5, 512), dtype=torch.bfloat16),
        output=torch.zeros((5, 512), dtype=torch.bfloat16),
        local_ids=torch.zeros((5, 2), dtype=torch.int32),
        local_weights=torch.ones((5, 2), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="max_tokens"):
        state.run(**too_many_tokens)

    empty_pool_run = dict(run_kw0, device_pool=torch.empty((0,), dtype=torch.uint8))
    with pytest.raises(ValueError, match="device_pool requires at least"):
        state.run(**empty_pool_run)


class _FakeCudaTensor:
    """CPU-backed tensor proxy reporting a CUDA device for host-only launch plumbing tests."""

    def __init__(self, tensor: torch.Tensor, device: torch.device):
        self._t = tensor
        self.device = device

    @property
    def ndim(self) -> int:
        return self._t.ndim

    @property
    def shape(self):
        return self._t.shape

    @property
    def dtype(self) -> torch.dtype:
        return self._t.dtype

    @property
    def nbytes(self) -> int:
        return self._t.nbytes

    def numel(self) -> int:
        return self._t.numel()

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def reshape(self, *args):
        return self._t.reshape(*args)

    def view(self, *args):
        return self._t.view(*args)

    def zero_(self):
        self._t.zero_()
        return self


@pytest.mark.parametrize(
    "ids_dtype,expected_id_align", [(torch.int32, 4), (torch.int64, 8)]
)
def test_launch_uses_run_compiled_device_scope_slot_limit_and_runtime_rt(
    monkeypatch, ids_dtype, expected_id_align
):
    import b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool as mod

    seen_devices = []
    seen_runs = []

    @contextmanager
    def fake_cuda_device(dev):
        seen_devices.append(dev)
        yield

    def fake_run_compiled(compiled, args):
        seen_runs.append((compiled, args))

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(mod, "run_compiled", fake_run_compiled)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: "fake-stream")

    dev = torch.device("cuda", 2)
    bundle = _make_dummy_compiled_bundle(
        max_tokens=4,
        k=512,
        inter=128,
        top_k=2,
        num_experts=8,
        ids_dtype=ids_dtype,
        weight_pack=W4A8_DEFAULT_WEIGHT_PACK,
    )
    slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _slab_layout_for(512, 128, "silu")

    # 2D scratch filled with non-zero bytes; out pre-filled to verify zero_output=False.
    scratch_raw = torch.full((4, bundle.inter_nbytes // 4), 7, dtype=torch.uint8)
    out_raw = torch.ones((2, 512), dtype=torch.bfloat16)
    gather_slots_raw = torch.arange(5, dtype=torch.int32)
    wait_slots_raw = torch.full((3,), -1, dtype=torch.int32)

    ret = launch_w4a8_tiny_decode_direct_pool(
        bundle,
        x=_FakeCudaTensor(torch.zeros((2, 512), dtype=torch.bfloat16), dev),
        device_pool=_FakeCudaTensor(
            torch.zeros((slab_bytes * 2,), dtype=torch.uint8), dev
        ),
        active_count=_FakeCudaTensor(torch.tensor([999], dtype=torch.int32), dev),
        gather_src_slots=_FakeCudaTensor(gather_slots_raw, dev),
        wait_comp_slots=_FakeCudaTensor(wait_slots_raw, dev),
        scratch=_FakeCudaTensor(scratch_raw, dev),
        topk_ids=_FakeCudaTensor(torch.zeros((2, 2), dtype=ids_dtype), dev),
        topk_weights=_FakeCudaTensor(torch.ones((2, 2), dtype=torch.float32), dev),
        out=_FakeCudaTensor(out_raw, dev),
        slab_bytes=slab_bytes,
        off_w1=off_w1,
        off_w2=off_w2,
        off_w1s=off_w1s,
        off_w2s=off_w2s,
        filter_mode=2,
        zero_output=False,
    )

    assert ret._t is out_raw
    # Scratch prefix was zeroed; output was preserved because zero_output=False.
    assert torch.all(scratch_raw == 0)
    assert torch.all(out_raw == 1)
    assert seen_devices == [dev]
    assert len(seen_runs) == 2
    assert seen_runs[0][0] is bundle.fc1
    assert seen_runs[1][0] is bundle.fc2
    for idx, (_compiled, args) in enumerate(seen_runs):
        assert len(args) == 16
        assert args[6]._assumed_align == expected_id_align
        assert args[8]._assumed_align == 4
        assert int(args[9]) == slab_bytes
        assert int(args[10]) == (off_w1 if idx == 0 else off_w2)
        assert int(args[11]) == (off_w1s if idx == 0 else off_w2s)
        assert int(args[12]) == 2  # filter_mode
        assert int(args[13]) == 3  # slot_limit = min(5, 3, 8)
        assert int(args[14]) == 4  # runtime_rt = m(2) * top_k(2)
        assert args[15] == "fake-stream"


# ---------------------------------------------------------------------------
# SM120 / SM121 GPU parity, two-pass, inactive-route, and CUDA-graph tests
# ---------------------------------------------------------------------------


def _make_w4a8_direct_pool_fixture(
    device: torch.device,
    *,
    num_experts: int,
    k: int,
    inter: int,
    activation: str,
    weight_pack: str,
    seed: int = 123,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_rows = 2 * inter if activation == "silu" else inter
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, w1_rows, k // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, k, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w1_scale = torch.randint(
        120,
        126,
        (num_experts, w1_rows, k // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_scale = torch.randint(
        120,
        126,
        (num_experts, k, inter // 32),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)

    prepared = _impl._prepare_w4a8_from_e8m0_source(
        w1_fp4=w1_fp4.clone(),
        w1_blockscale=w1_scale.clone(),
        w1_global_scale=ones,
        w2_fp4=w2_fp4.clone(),
        w2_blockscale=w2_scale.clone(),
        w2_global_scale=ones,
        activation=activation,
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
        weight_pack=weight_pack,
    )

    w1_e_bytes = prepared.w13_rp[0].numel() * prepared.w13_rp.element_size()
    w2_e_bytes = prepared.w2_rp[0].numel() * prepared.w2_rp.element_size()
    w1s_e_bytes = prepared.w13_sfb[0].numel() * prepared.w13_sfb.element_size()
    w2s_e_bytes = prepared.w2_sfb[0].numel() * prepared.w2_sfb.element_size()

    off_w1 = 0
    off_w2 = _align_up(off_w1 + w1_e_bytes, 16)
    off_w1s = _align_up(off_w2 + w2_e_bytes, 16)
    off_w2s = _align_up(off_w1s + w1s_e_bytes, 16)
    slab_bytes = _align_up(off_w2s + w2s_e_bytes, 16)

    # Place experts into permuted slots inside a larger pool to exercise indirect addressing.
    num_pool_slots = num_experts + 2
    stride = 3
    while math.gcd(stride, num_pool_slots) != 1:
        stride += 2
    slot_order = [(e * stride + 1) % num_pool_slots for e in range(num_experts)]
    assert len(set(slot_order)) == num_experts
    device_pool = torch.zeros(
        (num_pool_slots, slab_bytes), dtype=torch.uint8, device=device
    )
    for e, slot in enumerate(slot_order):
        device_pool[slot, off_w1 : off_w1 + w1_e_bytes].copy_(
            prepared.w13_rp[e].reshape(-1).view(torch.uint8)
        )
        device_pool[slot, off_w2 : off_w2 + w2_e_bytes].copy_(
            prepared.w2_rp[e].reshape(-1).view(torch.uint8)
        )
        device_pool[slot, off_w1s : off_w1s + w1s_e_bytes].copy_(
            prepared.w13_sfb[e].reshape(-1).view(torch.uint8)
        )
        device_pool[slot, off_w2s : off_w2s + w2s_e_bytes].copy_(
            prepared.w2_sfb[e].reshape(-1).view(torch.uint8)
        )

    return SimpleNamespace(
        prepared=prepared,
        device_pool=device_pool.reshape(-1),
        slot_order=slot_order,
        slab_bytes=slab_bytes,
        off_w1=off_w1,
        off_w2=off_w2,
        off_w1s=off_w1s,
        off_w2s=off_w2s,
    )


def _run_dense_tiny_decode_reference(
    *,
    prepared,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    activation: str,
    swiglu_limit: float | None,
    relu2_clamp_scale: float | None,
    weight_pack: str,
) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    top_k = int(topk_ids.shape[1])
    inter = int(prepared.intermediate_size)
    num_experts = int(prepared.num_experts)
    fc1, fc2 = _impl._get_tiny_decode_kernel(
        num_experts,
        m,
        k,
        inter,
        top_k,
        activation=activation,
        swiglu_limit=swiglu_limit,
        relu2_clamp_scale=relu2_clamp_scale,
        weight_pack=weight_pack,
        topk_ids_dtype=topk_ids.dtype,
        device=x.device,
    )
    inter_stride = (2 * inter) if activation == "silu" else inter
    inter_fp32 = torch.zeros(
        (m * top_k * inter_stride,), dtype=torch.float32, device=x.device
    )
    out = torch.zeros_like(x)
    MoETinyDecodeKernelBackend.launch(
        fc1,
        fc2,
        x=x,
        w13_rp=prepared.w13_rp,
        sfb13=prepared.w13_sfb,
        inter_fp32=inter_fp32,
        w2_rp=prepared.w2_rp,
        sfb2=prepared.w2_sfb,
        topk_ids=topk_ids.reshape(-1),
        topk_weights=topk_weights.reshape(-1),
        out=out,
        weight_pack=weight_pack,
    )
    return out


@_REQUIRE_SM120
@pytest.mark.parametrize(
    "activation,swiglu_limit,relu2_clamp_scale,weight_pack",
    [
        ("silu", None, None, W4A8_WEIGHT_PACK_STANDARD),
        ("silu", 10.0, None, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT),
        ("clamped_relu2", None, 12.0, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT),
    ],
)
def test_gpu_single_pass_and_dynamic_m_parity(
    activation, swiglu_limit, relu2_clamp_scale, weight_pack
):
    device = torch.device("cuda", 0)
    num_experts, k, inter, top_k, max_tokens = 8, 512, 128, 2, 4
    fixture = _make_w4a8_direct_pool_fixture(
        device,
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation=activation,
        weight_pack=weight_pack,
    )
    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=max_tokens,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        activation=activation,
        swiglu_limit=swiglu_limit,
        relu2_clamp_scale=relu2_clamp_scale,
        weight_pack=weight_pack,
    )
    plan = plan_w4a8_tiny_decode_direct_pool(inv, device=device)
    req = plan.request(
        name="w4a8-dp-parity",
        prepare_call=lambda _state: PreparedCall(
            run=lambda: None, produce=lambda: None
        ),
    )
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = session.prepare((req,))
    try:
        scratch_bytes = plan.memory_requirements().scratch[0].nbytes
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
        gather_src_slots = torch.tensor(
            fixture.slot_order, dtype=torch.int32, device=device
        )
        wait_comp_slots = torch.full(
            (num_experts,), -1, dtype=torch.int32, device=device
        )

        for m in (max_tokens, 2, 1):
            gen = torch.Generator(device=device).manual_seed(100 + m)
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
            topk_ids = torch.randint(
                0,
                num_experts,
                (m, top_k),
                dtype=torch.int32,
                device=device,
                generator=gen,
            )
            topk_weights = torch.rand(
                (m, top_k), dtype=torch.float32, device=device, generator=gen
            )
            ref = _run_dense_tiny_decode_reference(
                prepared=fixture.prepared,
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                activation=activation,
                swiglu_limit=swiglu_limit,
                relu2_clamp_scale=relu2_clamp_scale,
                weight_pack=weight_pack,
            )
            out = torch.empty_like(x)
            fused_moe.run_w4a8_tiny_decode_direct_pool(
                plan,
                a=x,
                local_ids=topk_ids,
                local_weights=topk_weights,
                device_pool=fixture.device_pool,
                active_count=active_count,
                gather_src_slots=gather_src_slots,
                wait_comp_slots=wait_comp_slots,
                scratch=scratch,
                output=out,
                slab_bytes=fixture.slab_bytes,
                off_w1=fixture.off_w1,
                off_w2=fixture.off_w2,
                off_w1s=fixture.off_w1s,
                off_w2s=fixture.off_w2s,
                filter_mode=0,
                zero_output=True,
            )
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    finally:
        result.close()
        session.close()


@_REQUIRE_SM120
def test_gpu_two_pass_filter_mode_and_inactive_rows_and_slot_limit_clamp():
    device = torch.device("cuda", 0)
    num_experts, k, inter, top_k, m = 8, 512, 128, 2, 4
    fixture = _make_w4a8_direct_pool_fixture(
        device,
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="clamped_relu2",
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )
    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=m,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        activation="clamped_relu2",
        relu2_clamp_scale=12.0,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )
    plan = plan_w4a8_tiny_decode_direct_pool(inv, device=device)
    req = plan.request(
        name="w4a8-dp-twopass",
        prepare_call=lambda _state: PreparedCall(
            run=lambda: None, produce=lambda: None
        ),
    )
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = session.prepare((req,))
    try:
        scratch_bytes = plan.memory_requirements().scratch[0].nbytes
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)

        # Compact slot table of length 6 (< num_experts=8), with active_count intentionally
        # oversized (10000) to verify runtime slot_limit clamping.
        slot_cap = 6
        active_count = torch.tensor([10000], dtype=torch.int32, device=device)
        gather_src_slots = torch.tensor(
            fixture.slot_order[:slot_cap], dtype=torch.int32, device=device
        )
        # Mark local experts 0, 2, 4 as resident hits (-1), 1, 3 as staged misses (>=0),
        # and mark local expert 5 as unmapped (-1 in gather_src_slots).
        gather_src_slots[5] = -1
        wait_comp_slots = torch.tensor(
            [-1, 0, -1, 1, -1, 2], dtype=torch.int32, device=device
        )

        gen = torch.Generator(device=device).manual_seed(777)
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
        # Mix hits (0, 2, 4), misses (1, 3), unmapped slot (5), negative sentinel (-1), and OOB (7).
        local_ids = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [-1, 7]], dtype=torch.int32, device=device
        )
        local_weights = torch.tensor(
            [[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.8, 0.2]],
            dtype=torch.float32,
            device=device,
        )

        # Exact hit-only (pass-1) and full (hits + misses) dense references.
        ref_hits_only = _run_dense_tiny_decode_reference(
            prepared=fixture.prepared,
            x=x,
            topk_ids=torch.tensor(
                [[0, -1], [2, -1], [4, -1], [-1, -1]], dtype=torch.int32, device=device
            ),
            topk_weights=torch.tensor(
                [[0.6, 0.0], [0.5, 0.0], [0.7, 0.0], [0.0, 0.0]],
                dtype=torch.float32,
                device=device,
            ),
            activation="clamped_relu2",
            swiglu_limit=None,
            relu2_clamp_scale=12.0,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
        ref_full = _run_dense_tiny_decode_reference(
            prepared=fixture.prepared,
            x=x,
            topk_ids=torch.tensor(
                [[0, 1], [2, 3], [4, -1], [-1, -1]], dtype=torch.int32, device=device
            ),
            topk_weights=torch.tensor(
                [[0.6, 0.4], [0.5, 0.5], [0.7, 0.0], [0.0, 0.0]],
                dtype=torch.float32,
                device=device,
            ),
            activation="clamped_relu2",
            swiglu_limit=None,
            relu2_clamp_scale=12.0,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )

        # Single-pass filter_mode=0
        out_single = torch.empty_like(x)
        fused_moe.run_w4a8_tiny_decode_direct_pool(
            plan,
            a=x,
            local_ids=local_ids,
            local_weights=local_weights,
            device_pool=fixture.device_pool,
            active_count=active_count,
            gather_src_slots=gather_src_slots,
            wait_comp_slots=wait_comp_slots,
            scratch=scratch,
            output=out_single,
            slab_bytes=fixture.slab_bytes,
            off_w1=fixture.off_w1,
            off_w2=fixture.off_w2,
            off_w1s=fixture.off_w1s,
            off_w2s=fixture.off_w2s,
            filter_mode=0,
            zero_output=True,
        )

        # Two-pass: filter_mode=1 (hits, zero_output=True), inspect pass-1 output before pass 2.
        out_twopass = torch.empty_like(x)
        fused_moe.run_w4a8_tiny_decode_direct_pool(
            plan,
            a=x,
            local_ids=local_ids,
            local_weights=local_weights,
            device_pool=fixture.device_pool,
            active_count=active_count,
            gather_src_slots=gather_src_slots,
            wait_comp_slots=wait_comp_slots,
            scratch=scratch,
            output=out_twopass,
            slab_bytes=fixture.slab_bytes,
            off_w1=fixture.off_w1,
            off_w2=fixture.off_w2,
            off_w1s=fixture.off_w1s,
            off_w2s=fixture.off_w2s,
            filter_mode=1,
            zero_output=True,
        )
        torch.cuda.synchronize(device)
        out_pass1 = out_twopass.clone()

        # Pass 1 must exactly match hit-only reference and must exclude misses on tokens 0 and 1.
        torch.testing.assert_close(out_pass1, ref_hits_only, atol=1e-2, rtol=1e-2)
        assert torch.all(out_pass1[3] == 0)
        assert not torch.allclose(out_pass1[:2], out_single[:2], atol=1e-2, rtol=1e-2)

        # Pass 2: filter_mode=2 (misses, zero_output=False) accumulates into pass-1 output.
        fused_moe.run_w4a8_tiny_decode_direct_pool(
            plan,
            a=x,
            local_ids=local_ids,
            local_weights=local_weights,
            device_pool=fixture.device_pool,
            active_count=active_count,
            gather_src_slots=gather_src_slots,
            wait_comp_slots=wait_comp_slots,
            scratch=scratch,
            output=out_twopass,
            slab_bytes=fixture.slab_bytes,
            off_w1=fixture.off_w1,
            off_w2=fixture.off_w2,
            off_w1s=fixture.off_w1s,
            off_w2s=fixture.off_w2s,
            filter_mode=2,
            zero_output=False,
        )
        torch.cuda.synchronize(device)

        # Token 3 has only inactive routes (-1 and OOB 7 >= slot_cap), so it must remain exact 0.
        assert torch.all(out_single[3] == 0)
        assert torch.all(out_twopass[3] == 0)
        torch.testing.assert_close(out_single, ref_full, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out_twopass, out_single, atol=1e-2, rtol=1e-2)
    finally:
        result.close()
        session.close()


@_REQUIRE_SM120
def test_gpu_sparse_clamped_relu2_max_tokens_16_parity():
    device = torch.device("cuda", 0)
    num_experts, k, inter, top_k, max_tokens = 256, 512, 128, 8, 16
    weight_pack = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    fixture = _make_w4a8_direct_pool_fixture(
        device,
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="clamped_relu2",
        weight_pack=weight_pack,
        seed=456,
    )
    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=max_tokens,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        activation="clamped_relu2",
        relu2_clamp_scale=12.0,
        weight_pack=weight_pack,
    )
    plan = plan_w4a8_tiny_decode_direct_pool(inv, device=device)
    req = plan.request(
        name="w4a8-dp-m16-sparse",
        prepare_call=lambda _state: PreparedCall(
            run=lambda: None, produce=lambda: None
        ),
    )
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = session.prepare((req,))
    try:
        scratch_bytes = plan.memory_requirements().scratch[0].nbytes
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
        gather_src_slots = torch.tensor(
            fixture.slot_order, dtype=torch.int32, device=device
        )
        wait_comp_slots = torch.full(
            (num_experts,), -1, dtype=torch.int32, device=device
        )

        for m in (16, 9, 1):
            gen = torch.Generator(device=device).manual_seed(900 + m)
            x = (
                torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
                * 0.25
            )
            topk_ids = torch.randint(
                0,
                num_experts,
                (m, top_k),
                dtype=torch.int32,
                device=device,
                generator=gen,
            )
            topk_weights = torch.rand(
                (m, top_k), dtype=torch.float32, device=device, generator=gen
            )
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
            # Dense tiny_decode supports up to m=8 for sparse clamped_relu2; split m > 8 into two slices.
            ref_parts = []
            for start in range(0, m, 8):
                end = min(start + 8, m)
                ref_parts.append(
                    _run_dense_tiny_decode_reference(
                        prepared=fixture.prepared,
                        x=x[start:end],
                        topk_ids=topk_ids[start:end],
                        topk_weights=topk_weights[start:end],
                        activation="clamped_relu2",
                        swiglu_limit=None,
                        relu2_clamp_scale=12.0,
                        weight_pack=weight_pack,
                    )
                )
            ref = torch.cat(ref_parts, dim=0)

            out = torch.empty_like(x)
            fused_moe.run_w4a8_tiny_decode_direct_pool(
                plan,
                a=x,
                local_ids=topk_ids,
                local_weights=topk_weights,
                device_pool=fixture.device_pool,
                active_count=active_count,
                gather_src_slots=gather_src_slots,
                wait_comp_slots=wait_comp_slots,
                scratch=scratch,
                output=out,
                slab_bytes=fixture.slab_bytes,
                off_w1=fixture.off_w1,
                off_w2=fixture.off_w2,
                off_w1s=fixture.off_w1s,
                off_w2s=fixture.off_w2s,
                filter_mode=0,
                zero_output=True,
            )
            torch.cuda.synchronize(device)
            # With top_k=8 concurrent BF16 scatter_add_bf16x2 atomics, non-associative
            # reduction order yields ~1 BF16 ULP variance even between two dense runs.
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            rel_l2 = (
                (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
            ).item()
            assert cos > 0.9999, f"m={m}: cos={cos}"
            assert rel_l2 < 1e-2, f"m={m}: rel_l2={rel_l2}"
            # Also verify exact elementwise bound against BF16 atomic reduction jitter (~2% of absmax).
            abs_tol = max(2e-2, 0.02 * ref.float().abs().max().item())
            torch.testing.assert_close(out, ref, atol=abs_tol, rtol=2e-2)
    finally:
        result.close()
        session.close()


@_REQUIRE_SM120
@pytest.mark.parametrize(
    "activation,swiglu_limit,relu2_clamp_scale",
    [
        ("silu", None, None),
        ("clamped_relu2", None, 12.0),
    ],
)
def test_gpu_k2_tail_and_int64_ids_parity(activation, swiglu_limit, relu2_clamp_scale):
    device = torch.device("cuda", 0)
    # inter=160 -> inter % 128 == 32 -> k2_tail_g32 == 1 > 0
    num_experts, k, inter, top_k, max_tokens = 8, 512, 160, 2, 4
    weight_pack = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    fixture = _make_w4a8_direct_pool_fixture(
        device,
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation=activation,
        weight_pack=weight_pack,
        seed=321,
    )
    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=max_tokens,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=torch.int64,
        activation=activation,
        swiglu_limit=swiglu_limit,
        relu2_clamp_scale=relu2_clamp_scale,
        weight_pack=weight_pack,
    )
    plan = plan_w4a8_tiny_decode_direct_pool(inv, device=device)
    req = plan.request(
        name="w4a8-dp-k2tail-i64",
        prepare_call=lambda _state: PreparedCall(
            run=lambda: None, produce=lambda: None
        ),
    )
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = session.prepare((req,))
    try:
        scratch_bytes = plan.memory_requirements().scratch[0].nbytes
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
        gather_src_slots = torch.tensor(
            fixture.slot_order, dtype=torch.int32, device=device
        )
        wait_comp_slots = torch.full(
            (num_experts,), -1, dtype=torch.int32, device=device
        )

        for m in (max_tokens, 2):
            gen = torch.Generator(device=device).manual_seed(600 + m)
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
            topk_ids = torch.randint(
                0,
                num_experts,
                (m, top_k),
                dtype=torch.int64,
                device=device,
                generator=gen,
            )
            topk_weights = torch.rand(
                (m, top_k), dtype=torch.float32, device=device, generator=gen
            )
            ref = _run_dense_tiny_decode_reference(
                prepared=fixture.prepared,
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                activation=activation,
                swiglu_limit=swiglu_limit,
                relu2_clamp_scale=relu2_clamp_scale,
                weight_pack=weight_pack,
            )
            out = torch.empty_like(x)
            fused_moe.run_w4a8_tiny_decode_direct_pool(
                plan,
                a=x,
                local_ids=topk_ids,
                local_weights=topk_weights,
                device_pool=fixture.device_pool,
                active_count=active_count,
                gather_src_slots=gather_src_slots,
                wait_comp_slots=wait_comp_slots,
                scratch=scratch,
                output=out,
                slab_bytes=fixture.slab_bytes,
                off_w1=fixture.off_w1,
                off_w2=fixture.off_w2,
                off_w1s=fixture.off_w1s,
                off_w2s=fixture.off_w2s,
                filter_mode=0,
                zero_output=True,
            )
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    finally:
        result.close()
        session.close()


@_REQUIRE_SM120
def test_gpu_cuda_graph_capture_and_replay():
    device = torch.device("cuda", 0)
    num_experts, k, inter, top_k, m = 8, 512, 128, 2, 2
    fixture = _make_w4a8_direct_pool_fixture(
        device,
        num_experts=num_experts,
        k=k,
        inter=inter,
        activation="silu",
        weight_pack=W4A8_DEFAULT_WEIGHT_PACK,
    )
    inv = W4a8TinyDecodeDirectPoolInvocation(
        max_tokens=m,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
    )
    plan = plan_w4a8_tiny_decode_direct_pool(inv, device=device)
    req = plan.request(
        name="w4a8-dp-graph",
        prepare_call=lambda _state: PreparedCall(
            run=lambda: None, produce=lambda: None
        ),
    )
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = session.prepare((req,))
    try:
        scratch_bytes = plan.memory_requirements().scratch[0].nbytes
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
        gather_src_slots = torch.tensor(
            fixture.slot_order, dtype=torch.int32, device=device
        )
        wait_comp_slots = torch.tensor(
            [-1, 0, -1, 1, -1, 2, -1, 3], dtype=torch.int32, device=device
        )
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        local_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
        local_weights = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32, device=device
        )
        out_graph = torch.empty_like(x)

        # Warmup before capture
        fused_moe.prepared_w4a8_tiny_decode_direct_pool(
            x,
            local_ids,
            local_weights,
            fixture.device_pool,
            active_count,
            gather_src_slots,
            wait_comp_slots,
            scratch,
            out_graph,
            fixture.slab_bytes,
            fixture.off_w1,
            fixture.off_w2,
            fixture.off_w1s,
            fixture.off_w2s,
            plan.handle,
            1,
            True,
        )
        fused_moe.prepared_w4a8_tiny_decode_direct_pool(
            x,
            local_ids,
            local_weights,
            fixture.device_pool,
            active_count,
            gather_src_slots,
            wait_comp_slots,
            scratch,
            out_graph,
            fixture.slab_bytes,
            fixture.off_w1,
            fixture.off_w2,
            fixture.off_w1s,
            fixture.off_w2s,
            plan.handle,
            2,
            False,
        )
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_moe.prepared_w4a8_tiny_decode_direct_pool(
                x,
                local_ids,
                local_weights,
                fixture.device_pool,
                active_count,
                gather_src_slots,
                wait_comp_slots,
                scratch,
                out_graph,
                fixture.slab_bytes,
                fixture.off_w1,
                fixture.off_w2,
                fixture.off_w1s,
                fixture.off_w2s,
                plan.handle,
                1,
                True,
            )
            fused_moe.prepared_w4a8_tiny_decode_direct_pool(
                x,
                local_ids,
                local_weights,
                fixture.device_pool,
                active_count,
                gather_src_slots,
                wait_comp_slots,
                scratch,
                out_graph,
                fixture.slab_bytes,
                fixture.off_w1,
                fixture.off_w2,
                fixture.off_w1s,
                fixture.off_w2s,
                plan.handle,
                2,
                False,
            )

        # Mutate inputs in place and replay
        x.copy_(torch.randn_like(x))
        local_ids.copy_(
            torch.tensor([[4, 5], [6, 7]], dtype=torch.int32, device=device)
        )
        local_weights.copy_(
            torch.tensor([[0.25, 0.75], [0.8, 0.2]], dtype=torch.float32, device=device)
        )
        graph.replay()
        torch.cuda.synchronize(device)

        out_eager = torch.empty_like(x)
        fused_moe.run_w4a8_tiny_decode_direct_pool(
            plan,
            a=x,
            local_ids=local_ids,
            local_weights=local_weights,
            device_pool=fixture.device_pool,
            active_count=active_count,
            gather_src_slots=gather_src_slots,
            wait_comp_slots=wait_comp_slots,
            scratch=scratch,
            output=out_eager,
            slab_bytes=fixture.slab_bytes,
            off_w1=fixture.off_w1,
            off_w2=fixture.off_w2,
            off_w1s=fixture.off_w1s,
            off_w2s=fixture.off_w2s,
            filter_mode=0,
            zero_output=True,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_graph, out_eager, atol=1e-2, rtol=1e-2)
    finally:
        result.close()
        session.close()
