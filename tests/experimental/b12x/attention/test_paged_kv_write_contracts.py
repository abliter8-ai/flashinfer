"""CPU and CUDA contract, aliasing, autograd, device-scoping, and fake-op tests for paged_kv_write."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.attention import paged_kv_write
from b12x.attention.paged_kv_write import _preparation as prep
from b12x.attention.paged_kv_write._tuning import PagedKVWriteQuery
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def _make_bf16_args(
    *,
    device: str | torch.device = "cuda:0",
    tokens: int = 4,
    pages: int = 2,
    page_size: int = 16,
    num_kv_heads: int = 2,
    head_dim_k: int = 32,
    head_dim_v: int = 32,
):
    return dict(
        key=torch.zeros(
            (tokens, num_kv_heads, head_dim_k), dtype=torch.bfloat16, device=device
        ),
        value=torch.zeros(
            (tokens, num_kv_heads, head_dim_v), dtype=torch.bfloat16, device=device
        ),
        k_cache=torch.zeros(
            (pages, page_size, num_kv_heads, head_dim_k),
            dtype=torch.bfloat16,
            device=device,
        ),
        v_cache=torch.zeros(
            (pages, page_size, num_kv_heads, head_dim_v),
            dtype=torch.bfloat16,
            device=device,
        ),
        slot_mapping=torch.zeros((tokens,), dtype=torch.int64, device=device),
    )


def _make_nvfp4_args(
    *,
    device: str | torch.device = "cuda:0",
    tokens: int = 4,
    pages: int = 2,
    page_size: int = 16,
    num_kv_heads: int = 2,
    head_dim_k: int = 32,
    head_dim_v: int = 32,
):
    return dict(
        key=torch.zeros(
            (tokens, num_kv_heads, head_dim_k), dtype=torch.bfloat16, device=device
        ),
        value=torch.zeros(
            (tokens, num_kv_heads, head_dim_v), dtype=torch.bfloat16, device=device
        ),
        k_cache=torch.zeros(
            (pages, page_size, num_kv_heads, head_dim_k // 2),
            dtype=torch.uint8,
            device=device,
        ),
        v_cache=torch.zeros(
            (pages, page_size, num_kv_heads, head_dim_v // 2),
            dtype=torch.uint8,
            device=device,
        ),
        k_scales=torch.zeros(
            (pages, page_size, num_kv_heads, head_dim_k // 16),
            dtype=torch.uint8,
            device=device,
        ),
        v_scales=torch.zeros(
            (pages, page_size, num_kv_heads, head_dim_v // 16),
            dtype=torch.uint8,
            device=device,
        ),
        slot_mapping=torch.zeros((tokens,), dtype=torch.int64, device=device),
    )


def test_strided_overlap_and_internal_layout_contracts_on_cpu():
    # 1. Interleaved 4D K/V caches from one allocation must be accepted as disjoint.
    packed = torch.zeros((3, 2, 2, 16, 64), dtype=torch.bfloat16)
    layer = packed[:, 1].transpose(1, 2)
    k_cache, v_cache = layer[..., :32], layer[..., 32:]
    prep._require_disjoint_operands(
        mutable=(("k_cache", k_cache), ("v_cache", v_cache)),
        read_only=(),
    )

    # 2. Fused QKV slices and interleaved caches must reject partial, shifted, or identical overlaps.
    v_partial = layer[..., 16:48]
    with pytest.raises(ValueError, match="overlap"):
        prep._require_disjoint_operands(
            mutable=(("k_cache", k_cache), ("v_cache", v_partial)),
            read_only=(),
        )
    with pytest.raises(ValueError, match="overlap"):
        prep._require_disjoint_operands(
            mutable=(("k_cache", k_cache), ("v_cache", k_cache)),
            read_only=(),
        )
    with pytest.raises(ValueError, match="overlap"):
        prep._require_disjoint_operands(
            mutable=(("k_cache", k_cache),),
            read_only=(("key", k_cache[0, :4]),),
        )

    # 3. NVFP4 D16 k_scales aliasing k_cache[..., :1] must be rejected.
    nv_k = torch.zeros((2, 16, 2, 8), dtype=torch.uint8)
    nv_v = torch.zeros((2, 16, 2, 8), dtype=torch.uint8)
    nv_ks_alias = nv_k[..., :1]
    with pytest.raises(ValueError, match="overlap"):
        prep._require_disjoint_operands(
            mutable=(("k_cache", nv_k), ("v_cache", nv_v), ("k_scales", nv_ks_alias)),
            read_only=(),
        )

    # 4. Non-nested valid nonoverlapping layout (3, 2, 16) stride (32, 48, 1) must be accepted,
    # whereas genuine self-overlap (4, 3, 16) stride (32, 48, 1) where (3,0,0)==(0,2,0) must fail.
    backing = torch.zeros((512,), dtype=torch.bfloat16)
    valid_non_nested = backing.as_strided((3, 2, 16), (32, 48, 1))
    paged_kv_write.check_layout(
        "valid_non_nested",
        valid_non_nested,
        device=torch.device("cpu"),
        rank=3,
        align=16,
    )
    self_overlapping = backing.as_strided((4, 3, 16), (32, 48, 1))
    with pytest.raises(ValueError, match="nonoverlapping"):
        paged_kv_write.check_layout(
            "self_overlapping",
            self_overlapping,
            device=torch.device("cpu"),
            rank=3,
            align=16,
        )

    # 5. Size-1 trailing dimension with non-unit stride (NVFP4 D16 scales and 1-token slots)
    # must pass check_layout and normalize to unit inner stride without copying.
    scale_pool = torch.zeros((2, 16, 2, 4), dtype=torch.uint8)
    d16_scale = scale_pool[..., :1]
    assert d16_scale.shape == (2, 16, 2, 1) and d16_scale.stride(-1) == 1
    d16_strided = scale_pool.as_strided((2, 16, 2, 1), (128, 8, 4, 2))
    paged_kv_write.check_layout(
        "k_scales", d16_strided, device=torch.device("cpu"), rank=4, align=1
    )
    norm_scale = prep._normalize_unit_inner_stride(d16_strided)
    assert (
        norm_scale.stride(-1) == 1 and norm_scale.data_ptr() == d16_strided.data_ptr()
    )

    slot_pool = torch.zeros((4,), dtype=torch.int64)
    one_slot = slot_pool[0:1:2]
    assert one_slot.shape == (1,) and one_slot.stride() == (2,)
    paged_kv_write.check_layout(
        "slot_mapping", one_slot, device=torch.device("cpu"), rank=1, align=8
    )
    norm_slot = prep._normalize_unit_inner_stride(one_slot)
    assert norm_slot.stride() == (1,) and norm_slot.data_ptr() == one_slot.data_ptr()

    # 6. Zero-stride (broadcast) layouts must never divide by zero in _layouts_overlap.
    scalar_src = torch.zeros((1,), dtype=torch.bfloat16)
    expanded = scalar_src.expand(2)
    other_buf = torch.zeros((2,), dtype=torch.bfloat16)
    l_exp = prep._coalesce_byte_layout(
        int(expanded.data_ptr()),
        tuple(expanded.shape),
        tuple(expanded.stride()),
        expanded.element_size(),
    )
    l_src = prep._coalesce_byte_layout(
        int(scalar_src.data_ptr()),
        tuple(scalar_src.shape),
        tuple(scalar_src.stride()),
        scalar_src.element_size(),
    )
    l_other = prep._coalesce_byte_layout(
        int(other_buf.data_ptr()),
        tuple(other_buf.shape),
        tuple(other_buf.stride()),
        other_buf.element_size(),
    )
    assert prep._layouts_overlap(l_exp, l_src)
    assert not prep._layouts_overlap(l_exp, l_other)

    # 7. Coalescing must sort by byte stride (not extent) so contiguous inner dims collapse
    # and large disjoint strided views reject overlap in O(1) via GCD instead of enumerating pages.
    big_a = prep._coalesce_byte_layout(0, (65536, 16, 1, 32), (1024, 64, 32, 1), 2)
    big_b = prep._coalesce_byte_layout(64, (65536, 16, 1, 32), (1088, 64, 32, 1), 2)
    assert big_a.width == 64 and big_b.width == 64
    assert big_a.dims == ((1048576, 128),)
    assert not prep._layouts_overlap(big_a, big_b)

    # 8. Interleaved circular continuation views (window_pages() / ring_pages() across
    # muse_glimmer, muse_spark, ergo, and inkling2) expose K and V over one reserved_backing
    # with identical page stride and page-aligned offsets separated by at least one window
    # (>= 1 page). Same-page K[p] and V[p] are disjoint for every p and must be accepted,
    # while sub-page shifts and colliding differing-page-stride views must still fail closed.
    for rows, window_pages, row_pages, heads, dim, dtype in (
        (8, 16, 128, 4, 128, torch.float8_e4m3fn),
        (4, 16, 64, 4, 128, torch.bfloat16),
        (4, 8, 64, 2, 128, torch.float8_e4m3fn),
        (4, 4, 32, 4, 128, torch.float8_e4m3fn),
        (4, 4, 40, 4, 128, torch.float8_e4m3fn),
    ):
        page_tokens = 128
        page_elems = page_tokens * heads * dim
        row_bytes = row_pages * page_elems * dtype.itemsize
        reserved_backing = torch.zeros((rows, row_bytes), dtype=torch.uint8)
        pages = (rows - 1) * row_pages + window_pages
        k_win = reserved_backing.view(dtype).as_strided(
            (pages, page_tokens, heads, dim),
            (page_elems, heads * dim, dim, 1),
            storage_offset=0,
        )
        v_win = reserved_backing.view(dtype).as_strided(
            (pages, page_tokens, heads, dim),
            (page_elems, heads * dim, dim, 1),
            storage_offset=window_pages * page_elems,
        )
        prep._require_disjoint_operands(
            mutable=(("k_cache", k_win), ("v_cache", v_win)),
            read_only=(),
        )
        # Half-page offset collides within every page p and must be rejected.
        v_half = reserved_backing.view(dtype).as_strided(
            (pages, page_tokens, heads, dim),
            (page_elems, heads * dim, dim, 1),
            storage_offset=page_elems // 2,
        )
        with pytest.raises(ValueError, match="overlap"):
            prep._require_disjoint_operands(
                mutable=(("k_cache", k_win), ("v_cache", v_half)),
                read_only=(),
            )
        # Read-only source overlapping the destination backing must still fail.
        with pytest.raises(ValueError, match="overlap"):
            prep._require_disjoint_operands(
                mutable=(("k_cache", k_win), ("v_cache", v_win)),
                read_only=(("key", k_win[0, :4]),),
            )

    # Differing page strides (e.g. NVFP4 data vs scale) where page p=1 collides must fail,
    # whereas non-overlapping page-interleaved [data, scale] per page succeeds.
    nv_slab = torch.zeros((4 * 256,), dtype=torch.uint8)
    nv_data = nv_slab.as_strided((4, 16, 2, 8), (256, 16, 8, 1), storage_offset=0)
    nv_scale_collide_p1 = nv_slab.as_strided(
        (4, 16, 2, 1), (32, 2, 1, 1), storage_offset=256
    )
    with pytest.raises(ValueError, match="overlap"):
        prep._require_disjoint_operands(
            mutable=(("k_cache", nv_data), ("k_scales", nv_scale_collide_p1)),
            read_only=(),
        )
    nv_interleaved = torch.zeros((4, 512), dtype=torch.uint8)
    nv_data_ok = nv_interleaved.as_strided(
        (4, 16, 2, 8), (512, 16, 8, 1), storage_offset=0
    )
    nv_scale_ok = nv_interleaved.as_strided(
        (4, 16, 2, 1), (512, 2, 1, 1), storage_offset=256
    )
    prep._require_disjoint_operands(
        mutable=(("k_cache", nv_data_ok), ("k_scales", nv_scale_ok)),
        read_only=(),
    )

    # Pointerless FakeTensor and meta tensors must still check storage aliasing
    # (never fail open on k_cache is v_cache or overlapping shared views).
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        fake_backing = torch.empty(
            (16, 64, 2, 128), dtype=torch.bfloat16, device="cuda:0"
        )
        page_elems = 64 * 2 * 128
        fk_win = fake_backing.as_strided(
            (4, 64, 2, 128), (page_elems, 2 * 128, 128, 1), storage_offset=0
        )
        fv_win = fake_backing.as_strided(
            (4, 64, 2, 128),
            (page_elems, 2 * 128, 128, 1),
            storage_offset=4 * page_elems,
        )
        # Page-disjoint window_pages() views on FakeTensor pass.
        prep._require_disjoint_operands(
            mutable=(("k_cache", fk_win), ("v_cache", fv_win)),
            read_only=(),
        )
        # Identical or overlapping FakeTensor caches must fail closed.
        with pytest.raises(ValueError, match="overlap"):
            prep._require_disjoint_operands(
                mutable=(("k_cache", fk_win), ("v_cache", fk_win)),
                read_only=(),
            )
        # Aliased FakeTensor with symbolic offset must fail closed.
        u_off = env.create_unbacked_symint()
        torch._check(u_off >= 0)
        torch._check(u_off <= page_elems)
        fv_sym = fake_backing.as_strided(
            (4, 64, 2, 128), (page_elems, 2 * 128, 128, 1), storage_offset=u_off
        )
        with pytest.raises(ValueError, match="overlap"):
            prep._require_disjoint_operands(
                mutable=(("k_cache", fk_win), ("v_cache", fv_sym)),
                read_only=(),
            )

    meta_a = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="meta")
    meta_b = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="meta")
    prep._require_disjoint_operands(
        mutable=(("k_cache", meta_a), ("v_cache", meta_b)),
        read_only=(),
    )
    with pytest.raises(ValueError, match="overlap"):
        prep._require_disjoint_operands(
            mutable=(("k_cache", meta_a), ("v_cache", meta_a)),
            read_only=(),
        )


def test_make_plan_and_materialize_validate_device_ordinal_and_scope(monkeypatch):
    with pytest.raises(ValueError, match="CUDA device"):
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device="cpu",
                num_kv_heads=2,
                head_dim_k=32,
                head_dim_v=32,
                page_size=16,
                kv_dtype=torch.bfloat16,
            )
        )

    for kv_dtype, expect_dummy in (
        (torch.bfloat16, True),
        (torch.float8_e4m3fn, False),
        ("nvfp4_4o6k", False),
        ("nvfp4_4o6kv", False),
    ):
        plan = paged_kv_write.plan(
            paged_kv_write.Caps(
                device="cuda:0",
                num_kv_heads=2,
                head_dim_k=32,
                head_dim_v=32,
                page_size=16,
                kv_dtype=kv_dtype,
            )
        )
        cfg = plan.contract.default_config(plan.query, None)
        selection = SimpleNamespace(config=cfg)

        with pytest.raises(RuntimeError, match="CUDA device ordinal"):
            plan._materialize(selection, SimpleNamespace(ordinal=None))
        for bad_ordinal in (False, True, -1, 1, 256, "0"):
            with pytest.raises(ValueError, match="does not match declared device"):
                plan._materialize(selection, SimpleNamespace(ordinal=bad_ordinal))

        events = []

        @contextmanager
        def _track_device(dev):
            events.append(("enter", torch.device(dev)))
            try:
                yield
            finally:
                events.append(("exit", torch.device(dev)))

        monkeypatch.setattr(torch.cuda, "device", _track_device)
        monkeypatch.setattr(
            prep,
            "compile_writer",
            lambda payload, ordinal: (events.append(("compile", ordinal)), "prog")[1],
        )
        monkeypatch.setattr(
            prep,
            "load_programs",
            lambda program: events.append(("load", program)),
        )
        monkeypatch.setattr(
            prep,
            "allocate_constant",
            lambda shape, dtype, device: (
                events.append(("alloc", torch.device(device))),
                torch.empty(shape, dtype=dtype),
            )[1],
        )
        monkeypatch.setattr(
            prep,
            "attach_programs",
            lambda state, *programs: (events.append(("attach", programs)), state)[1],
        )

        state = plan._materialize(selection, SimpleNamespace(ordinal=0))
        assert (state.dummy_scale is not None) == expect_dummy
        expected_events = [
            ("enter", torch.device("cuda:0")),
            ("compile", 0),
            ("load", "prog"),
            *([("alloc", torch.device("cuda:0"))] if expect_dummy else []),
            ("attach", ("prog",)),
            ("exit", torch.device("cuda:0")),
        ]
        assert events == expected_events


def test_prepared_run_rejects_mismatched_scales_and_enforces_autograd_on_cpu(
    monkeypatch,
):
    query_bf16 = PagedKVWriteQuery(
        num_kv_heads=1,
        head_dim_k=16,
        head_dim_v=16,
        page_size=16,
        kv_dtype="bfloat16",
        caller_owned_placeholders=True,
    )
    query_fp8 = PagedKVWriteQuery(
        num_kv_heads=1,
        head_dim_k=16,
        head_dim_v=16,
        page_size=16,
        kv_dtype="float8_e4m3fn",
        caller_owned_placeholders=True,
    )
    query_nvfp4 = PagedKVWriteQuery(
        num_kv_heads=1,
        head_dim_k=16,
        head_dim_v=16,
        page_size=16,
        kv_dtype="nvfp4_4o6kv",
    )
    seen = []

    class _Operand:
        def __init__(self, tensor):
            self.tensor = tensor

        def mark_layout_dynamic(self, **kwargs):
            return self

    def _fake_from_dlpack(tensor, **kwargs):
        assert not tensor.requires_grad
        return _Operand(tensor)

    monkeypatch.setattr(prep, "from_dlpack", _fake_from_dlpack)
    monkeypatch.setattr(prep, "run_compiled", lambda prog, args: seen.append(args))
    monkeypatch.setattr(prep, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())

    st_bf16 = prep.PreparedPagedKVWrite(query_bf16, torch.device("cpu"), object(), None)
    st_fp8 = prep.PreparedPagedKVWrite(query_fp8, torch.device("cpu"), object(), None)
    st_nv = prep.PreparedPagedKVWrite(query_nvfp4, torch.device("cpu"), object(), None)

    bf16_args = _make_bf16_args(
        device="cpu",
        tokens=2,
        pages=1,
        page_size=16,
        num_kv_heads=1,
        head_dim_k=16,
        head_dim_v=16,
    )
    one = torch.ones(1, dtype=torch.float32)

    # Mismatched scale arguments must raise instead of being silently ignored.
    with pytest.raises(ValueError, match="BF16 KV writes do not accept"):
        st_bf16.run(**bf16_args, k_scale=one, v_scale=one, dummy_scale=one)
    with pytest.raises(TypeError, match="torch.Tensor"):
        st_bf16.run(**(bf16_args | {"key": "not-a-tensor"}), dummy_scale=one)

    fp8_args = {
        **bf16_args,
        "k_cache": torch.zeros((1, 16, 1, 16), dtype=torch.float8_e4m3fn),
        "v_cache": torch.zeros((1, 16, 1, 16), dtype=torch.float8_e4m3fn),
    }
    with pytest.raises(ValueError, match="FP8 KV writes do not accept dummy_scale"):
        st_fp8.run(**fp8_args, k_scale=one, v_scale=one, dummy_scale=one)

    nv_args = _make_nvfp4_args(
        device="cpu",
        tokens=2,
        pages=1,
        page_size=16,
        num_kv_heads=1,
        head_dim_k=16,
        head_dim_v=16,
    )
    with pytest.raises(ValueError, match="do not accept dummy_scale"):
        st_nv.run(**nv_args, dummy_scale=one)

    # Autograd contract: grad-requiring destination always fails; grad-requiring source fails
    # under enable_grad() and succeeds (detached before from_dlpack) under no_grad().
    grad_k_cache = bf16_args["k_cache"].clone().requires_grad_(True)
    with torch.no_grad():
        with pytest.raises(
            RuntimeError, match="destination k_cache must not require grad"
        ):
            st_bf16.run(**(bf16_args | {"k_cache": grad_k_cache}), dummy_scale=one)

    grad_key = bf16_args["key"].clone().requires_grad_(True)
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="does not support autograd"):
            st_bf16.run(**(bf16_args | {"key": grad_key}), dummy_scale=one)

    with torch.no_grad():
        st_bf16.run(**(bf16_args | {"key": grad_key}), dummy_scale=one)
    assert len(seen) == 1

    # Retained fallback dummy_scale must obey the exact same autograd contract as explicit dummy_scale.
    grad_dummy = torch.ones(1, dtype=torch.float32, requires_grad=True)
    st_bf16_retained = prep.PreparedPagedKVWrite(
        PagedKVWriteQuery(
            num_kv_heads=1,
            head_dim_k=16,
            head_dim_v=16,
            page_size=16,
            kv_dtype="bfloat16",
            caller_owned_placeholders=False,
        ),
        torch.device("cpu"),
        object(),
        grad_dummy,
    )
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="does not support autograd"):
            st_bf16_retained.run(**bf16_args)
    with torch.inference_mode():
        st_bf16_retained.run(**bf16_args)
    assert len(seen) == 2


def test_fake_ops_validate_unprepared_plans_meta_symint_and_autograd_on_cpu():
    plan_bf16 = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    plan_bf16_caller = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
            caller_owned_placeholders=True,
        )
    )
    plan_fp8 = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.float8_e4m3fn,
        )
    )
    plan_nvfp4 = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype="nvfp4_4o6kv",
        )
    )
    for p in (plan_bf16, plan_bf16_caller, plan_fp8, plan_nvfp4):
        assert p._prepared is None

    # Allocate concrete (non-FakeTensor) placeholders outside FakeTensorMode to prove
    # prepared BF16 plans never mix concrete tensors into FakeTensorMode or Meta tracing.
    from torch._subclasses.fake_tensor import FakeTensor

    real_placeholder = torch.ones((1,), dtype=torch.float32)
    real_grad_placeholder = torch.ones((1,), dtype=torch.float32, requires_grad=True)
    assert not isinstance(real_placeholder, FakeTensor)
    assert not isinstance(real_grad_placeholder, FakeTensor)

    with FakeTensorMode():
        bf16_f = _make_bf16_args(device="cuda:0")
        nv_f = _make_nvfp4_args(device="cuda:0")
        scale_f = torch.ones((1,), dtype=torch.float32, device="cuda:0")

        # Valid fake dispatches leave unprepared plans untouched (zero lazy compile).
        paged_kv_write.run(plan_bf16, **bf16_f)
        paged_kv_write.run(plan_bf16_caller, **bf16_f, dummy_scale=scale_f)
        paged_kv_write.run(
            plan_fp8,
            **(
                bf16_f
                | {
                    "k_cache": torch.zeros(
                        (2, 16, 2, 32), dtype=torch.float8_e4m3fn, device="cuda:0"
                    ),
                    "v_cache": torch.zeros(
                        (2, 16, 2, 32), dtype=torch.float8_e4m3fn, device="cuda:0"
                    ),
                }
            ),
            k_scale=scale_f,
            v_scale=scale_f,
        )
        paged_kv_write.run(plan_nvfp4, **nv_f)
        for p in (plan_bf16, plan_bf16_caller, plan_fp8, plan_nvfp4):
            assert p._prepared is None

        # Format/op mismatches and missing caller-owned placeholder must fail closed.
        with pytest.raises(ValueError, match="paged_kv_write_scaled"):
            paged_kv_write.run(plan_nvfp4, **bf16_f)
        with pytest.raises(ValueError, match="requires an nvfp4"):
            paged_kv_write.run(plan_bf16, **nv_f)
        with pytest.raises(ValueError, match="requires one float32 placeholder"):
            paged_kv_write.run(plan_bf16_caller, **bf16_f)
        with pytest.raises(ValueError, match="do not accept dummy_scale"):
            paged_kv_write.run(plan_nvfp4, **nv_f, dummy_scale=scale_f)

        # Wrong device, short rows, mismatched page count, and autograd must fail closed.
        with pytest.raises(ValueError, match="cuda:0"):
            paged_kv_write.run(plan_bf16, **_make_bf16_args(device="cuda:1"))
        with pytest.raises(ValueError, match="fewer rows"):
            paged_kv_write.run(
                plan_bf16,
                **(
                    bf16_f
                    | {
                        "key": torch.zeros(
                            (2, 2, 32), dtype=torch.bfloat16, device="cuda:0"
                        )
                    }
                ),
            )
        with pytest.raises(ValueError, match="same page count"):
            paged_kv_write.run(
                plan_nvfp4,
                **(
                    nv_f
                    | {
                        "v_scales": torch.zeros(
                            (3, 16, 2, 2), dtype=torch.uint8, device="cuda:0"
                        )
                    }
                ),
            )
        with pytest.raises(
            RuntimeError, match="destination k_cache must not require grad"
        ):
            with torch.no_grad():
                paged_kv_write.run(
                    plan_bf16,
                    **(
                        bf16_f
                        | {"k_cache": bf16_f["k_cache"].clone().requires_grad_(True)}
                    ),
                )
        with pytest.raises(RuntimeError, match="does not support autograd"):
            with torch.enable_grad():
                paged_kv_write.run(
                    plan_bf16,
                    **(bf16_f | {"key": bf16_f["key"].clone().requires_grad_(True)}),
                )

        # Direct custom-op dispatch must also enforce autograd rejection for both ops.
        with pytest.raises(RuntimeError, match="does not support autograd"):
            with torch.enable_grad():
                torch.ops.b12x.paged_kv_write(
                    plan_bf16.handle,
                    bf16_f["key"].clone().requires_grad_(True),
                    bf16_f["value"],
                    bf16_f["k_cache"],
                    bf16_f["v_cache"],
                    bf16_f["slot_mapping"],
                    None,
                    None,
                    None,
                )
        with pytest.raises(RuntimeError, match="does not support autograd"):
            with torch.enable_grad():
                torch.ops.b12x.paged_kv_write_scaled(
                    plan_nvfp4.handle,
                    nv_f["key"].clone().requires_grad_(True),
                    nv_f["value"],
                    nv_f["k_cache"],
                    nv_f["k_scales"],
                    nv_f["v_cache"],
                    nv_f["v_scales"],
                    nv_f["slot_mapping"],
                )
        with torch.no_grad():
            torch.ops.b12x.paged_kv_write(
                plan_bf16.handle,
                bf16_f["key"].clone().requires_grad_(True),
                bf16_f["value"],
                bf16_f["k_cache"],
                bf16_f["v_cache"],
                bf16_f["slot_mapping"],
                None,
                None,
                None,
            )
        with torch.inference_mode():
            torch.ops.b12x.paged_kv_write_scaled(
                plan_nvfp4.handle,
                nv_f["key"].clone().requires_grad_(True),
                nv_f["value"],
                nv_f["k_cache"],
                nv_f["k_scales"],
                nv_f["v_cache"],
                nv_f["v_scales"],
                nv_f["slot_mapping"],
            )

        # Prepared BF16 plan holding a concrete fallback placeholder (allocated outside
        # FakeTensorMode) must trace cleanly without mixing real tensors into FakeTensorMode,
        # while still enforcing autograd on a grad-requiring retained placeholder.
        prepared_bf16 = paged_kv_write.plan(
            paged_kv_write.Caps(
                device="cuda:0",
                num_kv_heads=2,
                head_dim_k=32,
                head_dim_v=32,
                page_size=16,
                kv_dtype=torch.bfloat16,
            )
        )
        object.__setattr__(
            prepared_bf16,
            "_prepared",
            SimpleNamespace(
                closed=False,
                state=SimpleNamespace(
                    device=torch.device("cuda:0"),
                    dummy_scale=real_placeholder,
                ),
            ),
        )
        paged_kv_write.run(prepared_bf16, **bf16_f)
        object.__setattr__(
            prepared_bf16,
            "_prepared",
            SimpleNamespace(
                closed=False,
                state=SimpleNamespace(
                    device=torch.device("cuda:0"),
                    dummy_scale=real_grad_placeholder,
                ),
            ),
        )
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="does not support autograd"):
                paged_kv_write.run(prepared_bf16, **bf16_f)
        with torch.no_grad():
            paged_kv_write.run(prepared_bf16, **bf16_f)
        object.__setattr__(
            prepared_bf16,
            "_prepared",
            SimpleNamespace(
                closed=False,
                state=SimpleNamespace(
                    device=torch.device("cuda:0"),
                    dummy_scale=None,
                ),
            ),
        )
        with pytest.raises(ValueError, match="requires one float32 placeholder"):
            paged_kv_write.run(prepared_bf16, **bf16_f)

        # Manually mutated CPU plan must be rejected by fake dispatch.
        cpu_plan = paged_kv_write.plan(
            paged_kv_write.Caps(
                device="cuda:0",
                num_kv_heads=2,
                head_dim_k=32,
                head_dim_v=32,
                page_size=16,
                kv_dtype=torch.bfloat16,
            )
        )
        object.__setattr__(cpu_plan, "_device", torch.device("cpu"))
        with pytest.raises(ValueError, match="CUDA device"):
            paged_kv_write.run(cpu_plan, **_make_bf16_args(device="cpu"))

        # Unknown handle must raise.
        with pytest.raises(RuntimeError, match="does not name a live plan"):
            torch.ops.b12x.paged_kv_write(
                0,
                bf16_f["key"],
                bf16_f["value"],
                bf16_f["k_cache"],
                bf16_f["v_cache"],
                bf16_f["slot_mapping"],
                None,
                None,
                None,
            )

    # All-Meta tensors trace cleanly for both unprepared and prepared BF16 plans, and reject mixed Meta/CPU.
    meta_bf16 = _make_bf16_args(device="meta")
    meta_nv = _make_nvfp4_args(device="meta")
    paged_kv_write.run(plan_bf16, **meta_bf16)
    paged_kv_write.run(plan_nvfp4, **meta_nv)
    assert plan_bf16._prepared is None and plan_nvfp4._prepared is None

    object.__setattr__(
        prepared_bf16,
        "_prepared",
        SimpleNamespace(
            closed=False,
            state=SimpleNamespace(
                device=torch.device("cuda:0"),
                dummy_scale=real_placeholder,
            ),
        ),
    )
    paged_kv_write.run(prepared_bf16, **meta_bf16)
    object.__setattr__(
        prepared_bf16,
        "_prepared",
        SimpleNamespace(
            closed=False,
            state=SimpleNamespace(
                device=torch.device("cuda:0"),
                dummy_scale=real_grad_placeholder,
            ),
        ),
    )
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="does not support autograd"):
            paged_kv_write.run(prepared_bf16, **meta_bf16)
    with torch.no_grad():
        paged_kv_write.run(prepared_bf16, **meta_bf16)

    with pytest.raises(ValueError, match="meta"):
        paged_kv_write.run(
            plan_bf16,
            **(
                meta_bf16
                | {"v_cache": torch.zeros((2, 16, 2, 32), dtype=torch.bfloat16)}
            ),
        )

    # Unbacked SymInt dimensions must emit explicit symbolic geometry and bound runtime
    # checks without specialization or GuardOnDataDependentSymNode, and unavoidable
    # self-overlap (both concrete inner dims and geometry-constrained symbolic dims) must fail.
    import sympy
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env) as sym_mode:
        t_key = shape_env.create_unbacked_symint()
        t_val = shape_env.create_unbacked_symint()
        t_slot = shape_env.create_unbacked_symint()
        p_k = shape_env.create_unbacked_symint()
        p_v = shape_env.create_unbacked_symint()
        h_sym = shape_env.create_unbacked_symint()
        ps_sym = shape_env.create_unbacked_symint()
        dk_sym = shape_env.create_unbacked_symint()
        dv_sym = shape_env.create_unbacked_symint()
        tk_expr = t_key.node.expr
        tv_expr = t_val.node.expr
        ts_expr = t_slot.node.expr
        pk_expr = p_k.node.expr
        pv_expr = p_v.node.expr
        h_expr = h_sym.node.expr
        ps_expr = ps_sym.node.expr
        dk_expr = dk_sym.node.expr
        dv_expr = dv_sym.node.expr
        base_bf16 = sym_mode.from_tensor(
            torch.zeros((1,), dtype=torch.bfloat16, device="meta")
        )
        base_i64 = sym_mode.from_tensor(
            torch.zeros((1,), dtype=torch.int64, device="meta")
        )
        sym_args = dict(
            key=base_bf16.new_empty((t_key, h_sym, dk_sym), device="cuda:0"),
            value=base_bf16.new_empty((t_val, h_sym, dv_sym), device="cuda:0"),
            k_cache=base_bf16.new_empty((p_k, ps_sym, h_sym, dk_sym), device="cuda:0"),
            v_cache=base_bf16.new_empty((p_v, ps_sym, h_sym, dv_sym), device="cuda:0"),
            slot_mapping=base_i64.new_empty((t_slot,), device="cuda:0"),
        )
        paged_kv_write.run(plan_bf16, **sym_args)
        for dim in (
            *sym_args["key"].shape,
            *sym_args["value"].shape,
            *sym_args["k_cache"].shape,
            *sym_args["v_cache"].shape,
            *sym_args["slot_mapping"].shape,
        ):
            assert isinstance(dim, torch.SymInt)
        for free_sym in (tk_expr, tv_expr, ts_expr, pk_expr):
            assert free_sym not in shape_env.replacements
        assert_exprs = {
            ra.expr for ras in shape_env.deferred_runtime_asserts.values() for ra in ras
        }
        for required_guard in (
            sympy.Eq(h_expr, 2),
            sympy.Eq(ps_expr, 16),
            sympy.Eq(dk_expr, 32),
            sympy.Eq(dv_expr, 32),
            sympy.Eq(pk_expr, pv_expr),
            ts_expr <= tk_expr,
            ts_expr <= tv_expr,
        ):
            assert required_guard in assert_exprs, (
                f"missing symbolic guard {required_guard} in {assert_exprs}"
            )

        # 1) Provable self-overlap on concrete inner dims with non-empty symbolic page count
        # must fail, whereas a symbolically empty tensor (t == 0, 0 slots) must be accepted.
        p_nonempty = shape_env.create_unbacked_symint()
        torch._check(p_nonempty >= 1)
        bad_k = base_bf16.new_empty(
            (p_nonempty, 16, 2, 32), device="cuda:0"
        ).as_strided((p_nonempty, 16, 2, 32), (512, 32, 0, 1))
        good_v = base_bf16.new_empty((p_nonempty, 16, 2, 32), device="cuda:0")
        good_kv = base_bf16.new_empty((t_slot, 2, 32), device="cuda:0")
        with pytest.raises((ValueError, RuntimeError), match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=good_kv,
                value=good_kv,
                k_cache=bad_k,
                v_cache=good_v,
                slot_mapping=sym_args["slot_mapping"],
            )

        t_maybe_empty = shape_env.create_unbacked_symint()
        t_maybe_expr = t_maybe_empty.node.expr
        empty_key = base_bf16.new_empty((2, 2, 32), device="cuda:0").as_strided(
            (t_maybe_empty, 2, 32), (64, 0, 1)
        )
        empty_val = base_bf16.new_empty((t_maybe_empty, 2, 32), device="cuda:0")
        zero_slots = base_i64.new_empty((0,), device="cuda:0")
        good_k_conc = base_bf16.new_empty((2, 16, 2, 32), device="cuda:0")
        good_v_conc = base_bf16.new_empty((2, 16, 2, 32), device="cuda:0")
        paged_kv_write.run(
            plan_bf16,
            key=empty_key,
            value=empty_val,
            k_cache=good_k_conc,
            v_cache=good_v_conc,
            slot_mapping=zero_slots,
        )
        assert shape_env.replacements.get(t_maybe_expr) == 0

        # 2) Unavoidable self-overlap on a geometry-constrained symbolic head axis must fail
        # both with concrete strides (stride 8 < head_dim 32) and with symbolic strides
        # derived from the symbolic head dimension (16 * h == 32 on two distinct axes).
        h_overlap = shape_env.create_unbacked_symint()
        bad_k_sym_head = base_bf16.new_empty(
            (2, 16, 2, 32), device="cuda:0"
        ).as_strided((2, 16, h_overlap, 32), (1024, 64, 8, 1))
        with pytest.raises(ValueError, match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=good_kv,
                value=good_kv,
                k_cache=bad_k_sym_head,
                v_cache=good_v_conc,
                slot_mapping=sym_args["slot_mapping"],
            )

        h_stride_overlap = shape_env.create_unbacked_symint()
        bad_k_sym_stride = base_bf16.new_empty(
            (2, 16, 2, 32), device="cuda:0"
        ).as_strided(
            (2, 16, h_stride_overlap, 32),
            (1024, 16 * h_stride_overlap, 16 * h_stride_overlap, 1),
        )
        with pytest.raises(ValueError, match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=good_kv,
                value=good_kv,
                k_cache=bad_k_sym_stride,
                v_cache=good_v_conc,
                slot_mapping=sym_args["slot_mapping"],
            )

        # 3) Algebraic symbolic constraint (4 * u == page_size=16 -> u = 4 -> strides 8*u == 32)
        # must resolve through ShapeEnv and fail internal-overlap detection.
        u_alg = shape_env.create_unbacked_symint()
        bad_k_alg = base_bf16.new_empty((2, 16, 2, 32), device="cuda:0").as_strided(
            (2, 4 * u_alg, 2, 32),
            (1024, 8 * u_alg, 8 * u_alg, 1),
        )
        with pytest.raises(ValueError, match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=good_kv,
                value=good_kv,
                k_cache=bad_k_alg,
                v_cache=good_v_conc,
                slot_mapping=sym_args["slot_mapping"],
            )

        # 4) Independent symbolic strides with colliding rational ratio (8*s == 8*s on two
        # non-singleton axes) must fail, while nested non-overlapping symbolic strides pass.
        s_free = shape_env.create_unbacked_symint()
        bad_k_free_sym = base_bf16.new_empty(
            (2, 16, 2, 32), device="cuda:0"
        ).as_strided((2, 16, 2, 32), (1024, 8 * s_free, 8 * s_free, 1))
        with pytest.raises(ValueError, match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=good_kv,
                value=good_kv,
                k_cache=bad_k_free_sym,
                v_cache=good_v_conc,
                slot_mapping=sym_args["slot_mapping"],
            )
        good_k_free_sym = base_bf16.new_empty(
            (2, 16, 2, 32), device="cuda:0"
        ).as_strided((2, 16, 2, 32), (1024 * s_free, 64 * s_free, 32 * s_free, 1))
        paged_kv_write.run(
            plan_bf16,
            key=good_kv,
            value=good_kv,
            k_cache=good_k_free_sym,
            v_cache=good_v_conc,
            slot_mapping=sym_args["slot_mapping"],
        )

        # 5) Symbolic extent with colliding strides (both symbolic (32*s, 32*s, 1) and
        # concrete (32, 32, 1)) and lower bound (t >= 4 from 4 slots) must fail.
        t_bound = shape_env.create_unbacked_symint()
        s_key = shape_env.create_unbacked_symint()
        bad_key_sym = base_bf16.new_empty((4, 2, 32), device="cuda:0").as_strided(
            (t_bound, 2, 32), (32 * s_key, 32 * s_key, 1)
        )
        good_val_4 = base_bf16.new_empty((4, 2, 32), device="cuda:0")
        slots_4 = base_i64.new_empty((4,), device="cuda:0")
        with pytest.raises((ValueError, RuntimeError), match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=bad_key_sym,
                value=good_val_4,
                k_cache=good_k_conc,
                v_cache=good_v_conc,
                slot_mapping=slots_4,
            )

        t_conc_stride = shape_env.create_unbacked_symint()
        bad_key_conc_stride = base_bf16.new_empty(
            (4, 2, 32), device="cuda:0"
        ).as_strided((t_conc_stride, 2, 32), (32, 32, 1))
        with pytest.raises((ValueError, RuntimeError), match="nonoverlapping"):
            paged_kv_write.run(
                plan_bf16,
                key=bad_key_conc_stride,
                value=good_val_4,
                k_cache=good_k_conc,
                v_cache=good_v_conc,
                slot_mapping=slots_4,
            )
    assert plan_bf16._prepared is None

    # Released plan must fail closed.
    object.__setattr__(plan_bf16, "_prepared", SimpleNamespace(closed=True))
    with pytest.raises(RuntimeError, match="released"):
        paged_kv_write.run(plan_bf16, **meta_bf16)


@contextmanager
def _prepare_cuda(caps: paged_kv_write.Caps, args: dict):
    decl = paged_kv_write.plan(caps)
    with PreparationSession(
        device=caps.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="paged_kv_write_contract",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.run(**args)),
                ),
            )
        )
        session.freeze()
        yield decl


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_aliasing_rejection_autograd_detach_and_size1_strides_on_sm120():
    device = require_b12x()

    # 1. BF16: aliasing rejected before mutating canary; read-only requires_grad works under no_grad/inference_mode.
    bf16_caps = paged_kv_write.Caps(
        device=device,
        num_kv_heads=2,
        head_dim_k=32,
        head_dim_v=32,
        page_size=16,
        kv_dtype=torch.bfloat16,
    )
    bf16_args = _make_bf16_args(device=device, tokens=3, pages=2)
    bf16_args["key"].copy_(torch.randn_like(bf16_args["key"]))
    bf16_args["value"].copy_(torch.randn_like(bf16_args["value"]))
    bf16_args["slot_mapping"].copy_(
        torch.tensor([0, 17, -1], dtype=torch.int64, device=device)
    )

    with _prepare_cuda(bf16_caps, bf16_args) as plan:
        # Overlapping k_cache == v_cache must raise before touching canary values.
        canary = torch.full_like(bf16_args["k_cache"], 7.0)
        with pytest.raises(ValueError, match="overlap"):
            paged_kv_write.run(
                plan, **(bf16_args | {"k_cache": canary, "v_cache": canary})
            )
        assert torch.equal(canary, torch.full_like(canary, 7.0))

        # Autograd: enable_grad rejects requires_grad key before mutating either cache
        # (via both public run() and direct custom-op dispatch); no_grad and inference_mode succeed.
        grad_key = bf16_args["key"].clone().requires_grad_(True)
        k_canary = torch.full_like(bf16_args["k_cache"], 7.0)
        v_canary = torch.full_like(bf16_args["v_cache"], 9.0)
        bf16_args["k_cache"].copy_(k_canary)
        bf16_args["v_cache"].copy_(v_canary)
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="does not support autograd"):
                paged_kv_write.run(plan, **(bf16_args | {"key": grad_key}))
            with pytest.raises(RuntimeError, match="does not support autograd"):
                torch.ops.b12x.paged_kv_write(
                    plan.handle,
                    grad_key,
                    bf16_args["value"],
                    bf16_args["k_cache"],
                    bf16_args["v_cache"],
                    bf16_args["slot_mapping"],
                    None,
                    None,
                    None,
                )
        torch.cuda.synchronize(device)
        assert torch.equal(bf16_args["k_cache"], k_canary)
        assert torch.equal(bf16_args["v_cache"], v_canary)

        with torch.no_grad():
            paged_kv_write.run(plan, **(bf16_args | {"key": grad_key}))
        torch.cuda.synchronize(device)
        assert torch.equal(bf16_args["k_cache"][0, 0], bf16_args["key"][0])
        assert torch.equal(bf16_args["k_cache"][1, 1], bf16_args["key"][1])
        assert torch.equal(bf16_args["v_cache"][0, 0], bf16_args["value"][0])
        assert torch.equal(bf16_args["v_cache"][1, 1], bf16_args["value"][1])

        bf16_args["k_cache"].copy_(k_canary)
        bf16_args["v_cache"].copy_(v_canary)
        with torch.inference_mode():
            paged_kv_write.run(plan, **(bf16_args | {"key": grad_key}))
        torch.cuda.synchronize(device)
        assert torch.equal(bf16_args["k_cache"][0, 0], bf16_args["key"][0])
        assert torch.equal(bf16_args["k_cache"][1, 1], bf16_args["key"][1])
        assert torch.equal(bf16_args["v_cache"][0, 0], bf16_args["value"][0])
        assert torch.equal(bf16_args["v_cache"][1, 1], bf16_args["value"][1])

        # Non-unit stride on 1-token slot_mapping works cleanly on CUDA.
        slot_backing = torch.tensor([5, 99, 12, 88], dtype=torch.int64, device=device)
        one_slot = slot_backing[0:1:2]
        assert one_slot.shape == (1,) and one_slot.stride() == (2,)
        bf16_args["k_cache"].zero_()
        bf16_args["v_cache"].zero_()
        paged_kv_write.run(plan, **(bf16_args | {"slot_mapping": one_slot}))
        torch.cuda.synchronize(device)
        assert torch.equal(bf16_args["k_cache"][0, 5], bf16_args["key"][0])
        assert torch.equal(bf16_args["v_cache"][0, 5], bf16_args["value"][0])

    # 2. NVFP4 head_dim=16: size-1 trailing scale dim with non-unit stride + independent oracle +
    # canary preservation across untouched slots and unused sibling scale-pool lanes + fullgraph compile.
    from .test_qsa_nvfp4_4o6kv import quantize_nvfp4_4o6_reference

    nv_caps = paged_kv_write.Caps(
        device=device,
        num_kv_heads=2,
        head_dim_k=16,
        head_dim_v=16,
        page_size=16,
        kv_dtype="nvfp4_4o6kv",
    )
    nv_args = _make_nvfp4_args(
        device=device,
        tokens=2,
        pages=2,
        page_size=16,
        num_kv_heads=2,
        head_dim_k=16,
        head_dim_v=16,
    )
    gen = torch.Generator(device="cpu").manual_seed(1234)
    nv_args["key"].copy_(
        (torch.randn((2, 2, 16), generator=gen) * 3.5).to(
            device=device, dtype=torch.bfloat16
        )
    )
    nv_args["value"].copy_(
        (torch.randn((2, 2, 16), generator=gen) * 2.5).to(
            device=device, dtype=torch.bfloat16
        )
    )
    nv_args["slot_mapping"].copy_(
        torch.tensor([3, 19], dtype=torch.int64, device=device)
    )

    exp_k_packed, exp_k_scales = quantize_nvfp4_4o6_reference(
        nv_args["key"], use_4o6=True
    )
    exp_v_packed, exp_v_scales = quantize_nvfp4_4o6_reference(
        nv_args["value"], use_4o6=True
    )
    assert int(exp_k_scales.count_nonzero()) == exp_k_scales.numel()
    assert int(exp_v_scales.count_nonzero()) == exp_v_scales.numel()

    # Give k_scales/v_scales non-unit trailing stride on size-1 inner dim inside a 4-lane pool.
    ks_pool = torch.empty((2, 16, 2, 4), dtype=torch.uint8, device=device)
    vs_pool = torch.empty((2, 16, 2, 4), dtype=torch.uint8, device=device)
    nv_args["k_scales"] = ks_pool.as_strided((2, 16, 2, 1), (128, 8, 4, 2))
    nv_args["v_scales"] = vs_pool.as_strided((2, 16, 2, 1), (128, 8, 4, 2))

    with _prepare_cuda(nv_caps, nv_args) as nv_plan:
        # Aliasing k_scales into k_cache and direct scaled-op autograd must fail before mutating canaries.
        nv_args["k_cache"].fill_(42)
        nv_args["v_cache"].fill_(43)
        ks_pool.fill_(0x5A)
        vs_pool.fill_(0xA5)
        with pytest.raises(ValueError, match="overlap"):
            paged_kv_write.run(
                nv_plan,
                **(nv_args | {"k_scales": nv_args["k_cache"][..., :1]}),
            )
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="does not support autograd"):
                torch.ops.b12x.paged_kv_write_scaled(
                    nv_plan.handle,
                    nv_args["key"].clone().requires_grad_(True),
                    nv_args["value"],
                    nv_args["k_cache"],
                    nv_args["k_scales"],
                    nv_args["v_cache"],
                    nv_args["v_scales"],
                    nv_args["slot_mapping"],
                )
        torch.cuda.synchronize(device)
        assert torch.equal(nv_args["k_cache"], torch.full_like(nv_args["k_cache"], 42))
        assert torch.equal(nv_args["v_cache"], torch.full_like(nv_args["v_cache"], 43))
        assert torch.equal(ks_pool, torch.full_like(ks_pool, 0x5A))
        assert torch.equal(vs_pool, torch.full_like(vs_pool, 0xA5))

        def _build_expected_buffers():
            kc = torch.full_like(nv_args["k_cache"], 0x33)
            vc = torch.full_like(nv_args["v_cache"], 0x44)
            kp = torch.full_like(ks_pool, 0x5A)
            vp = torch.full_like(vs_pool, 0xA5)
            for tok, slot in enumerate((3, 19)):
                page, offset = divmod(slot, 16)
                kc[page, offset] = exp_k_packed[tok]
                vc[page, offset] = exp_v_packed[tok]
                kp[page, offset, :, 0] = exp_k_scales[tok, :, 0]
                vp[page, offset, :, 0] = exp_v_scales[tok, :, 0]
            return kc, vc, kp, vp

        exp_kc, exp_vc, exp_ks_pool, exp_vs_pool = _build_expected_buffers()

        # Eager parity against independent NVFP4 4o6 oracle + sentinel preservation.
        nv_args["k_cache"].fill_(0x33)
        nv_args["v_cache"].fill_(0x44)
        ks_pool.fill_(0x5A)
        vs_pool.fill_(0xA5)
        paged_kv_write.run(nv_plan, **nv_args)
        torch.cuda.synchronize(device)
        assert torch.equal(nv_args["k_cache"], exp_kc)
        assert torch.equal(nv_args["v_cache"], exp_vc)
        assert torch.equal(ks_pool, exp_ks_pool)
        assert torch.equal(vs_pool, exp_vs_pool)

        # torch.compile(fullgraph=True) parity against independent oracle + sentinel preservation.
        nv_args["k_cache"].fill_(0x33)
        nv_args["v_cache"].fill_(0x44)
        ks_pool.fill_(0x5A)
        vs_pool.fill_(0xA5)

        @torch.compile(fullgraph=True)
        def _compiled_nvfp4(k, v, kc, vc, ks, vs, sm):
            paged_kv_write.run(
                nv_plan,
                key=k,
                value=v,
                k_cache=kc,
                v_cache=vc,
                k_scales=ks,
                v_scales=vs,
                slot_mapping=sm,
            )

        _compiled_nvfp4(
            nv_args["key"],
            nv_args["value"],
            nv_args["k_cache"],
            nv_args["v_cache"],
            nv_args["k_scales"],
            nv_args["v_scales"],
            nv_args["slot_mapping"],
        )
        torch.cuda.synchronize(device)
        assert torch.equal(nv_args["k_cache"], exp_kc)
        assert torch.equal(nv_args["v_cache"], exp_vc)
        assert torch.equal(ks_pool, exp_ks_pool)
        assert torch.equal(vs_pool, exp_vs_pool)

        # Compiled calls defer cross-operand pointer overlap to runtime and still reject
        # aliased destinations on execution without mutating destination canaries.
        nv_args["k_cache"].fill_(0x66)
        ks_pool.fill_(0x77)
        vs_pool.fill_(0x88)
        with pytest.raises(ValueError, match="overlap"):
            _compiled_nvfp4(
                nv_args["key"],
                nv_args["value"],
                nv_args["k_cache"],
                nv_args["k_cache"],
                nv_args["k_scales"],
                nv_args["v_scales"],
                nv_args["slot_mapping"],
            )
        torch.cuda.synchronize(device)
        assert torch.equal(
            nv_args["k_cache"], torch.full_like(nv_args["k_cache"], 0x66)
        )
        assert torch.equal(ks_pool, torch.full_like(ks_pool, 0x77))
        assert torch.equal(vs_pool, torch.full_like(vs_pool, 0x88))
