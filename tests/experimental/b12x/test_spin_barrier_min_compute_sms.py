"""CPU and SM120 GPU verification for spin-barrier require_min_compute_sms() guards.

Covers cooperative and non-cooperative spin-barrier launchers across b12x:
  - dsa_indexer FP8 & MXFP4 fused_indexer (eager, prepared replay, and MXFP4 states)
  - fused_moe micro kernels (MoEMicroKernelBackend & MoEMicroKernelW4A16SmallMDirect)
  - fused_moe dynamic kernels (MoEDynamicKernelBackend & P8DynamicKernelBackend)
  - Prefill128x256 Stream-K dense GEMM and SwiGLU-quant kernels
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import compile_only_launches
from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import (
    get_num_sm,
    require_min_compute_sms,
    track_capture_min_compute_sms,
)


def _mock_active_sms(
    monkeypatch: pytest.MonkeyPatch, initial: int = 188
) -> dict[str, int]:
    """Patch device_utils so require_min_compute_sms sees a deterministic live SM partition."""
    state = {"sms": initial}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    # Modules imported during the test must not retain a mocked get_active_sm_count.
    monkeypatch.setattr(
        device_utils,
        "_active_green_ctx_sm_count",
        lambda _ordinal, *, stream=None: state["sms"],
    )
    return state


def test_require_min_compute_sms_skips_during_compile_only_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_active_sms(monkeypatch, initial=110)

    with compile_only_launches():
        with track_capture_min_compute_sms() as tracker:
            # Must neither fail against 110-SM host nor pollute capture tracker.
            require_min_compute_sms(
                188, device=torch.device("cuda", 0), owner="compile-only"
            )
        assert tracker["min_compute_sms"] == 0

        # Invalid non-positive CTA counts are still rejected during compile-only discovery.
        with pytest.raises(ValueError, match="positive CTA count"):
            require_min_compute_sms(
                0, device=torch.device("cuda", 0), owner="compile-only"
            )


def test_fused_indexer_fp8_and_mxfp4_enforce_and_record_min_compute_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.dsa_indexer import (
        _mxfp4_preparation as mxfp4_prep,
        fused_indexer,
        mxfp4,
    )

    state = _mock_active_sms(monkeypatch, initial=188)
    launched: list[object] = []

    monkeypatch.setattr(fused_indexer, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(fused_indexer, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(
        fused_indexer,
        "_launch_fused",
        lambda kernel, _args, _kt, _pol, *, launcher=None: launched.append(
            launcher if launcher is not None else kernel
        ),
    )

    rows, heads, topk, pages = 1, 32, 512, 256
    q = torch.empty((rows, heads, 128), dtype=torch.uint8)
    w = torch.empty((rows, heads), dtype=torch.float32)
    kq = torch.empty((pages, 64, 128), dtype=torch.uint8)
    ks = torch.empty((pages, 64), dtype=torch.float32)
    pt = torch.zeros((rows, pages), dtype=torch.int32)
    sl = torch.full((rows,), pages * 64, dtype=torch.int32)
    fake_launcher = object()

    # 1. Prepared cooperative FP8 replay: 188-SM succeeds & records 188; 110-SM fails closed.
    state["sms"] = 188
    launched.clear()
    with track_capture_min_compute_sms() as tracker:
        fused_indexer.run_fused_paged_indexer(
            q_bytes=q,
            weights=w,
            k_quant_bytes=kq,
            k_scales=ks,
            real_page_table=pt,
            seqlens=sl,
            num_heads=heads,
            topk=topk,
            ctas_per_group=188,
            merge_threshold=0,
            launcher=fake_launcher,
        )
    assert tracker["min_compute_sms"] == 188
    assert launched == [fake_launcher]

    state["sms"] = 110
    launched.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"DSAFusedIndexerKernel requires 188 co-resident SMs.*exposes 110",
        ):
            fused_indexer.run_fused_paged_indexer(
                q_bytes=q,
                weights=w,
                k_quant_bytes=kq,
                k_scales=ks,
                real_page_table=pt,
                seqlens=sl,
                num_heads=heads,
                topk=topk,
                ctas_per_group=188,
                merge_threshold=0,
                launcher=fake_launcher,
            )
    assert tracker["min_compute_sms"] == 0
    assert launched == []

    # 2. Prepared serial (merge_threshold=_FORCE_LAST_CTA) and single-CTA skip the SM floor.
    for ctas, thresh in ((188, fused_indexer._FORCE_LAST_CTA), (1, 0)):
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            fused_indexer.run_fused_paged_indexer(
                q_bytes=q,
                weights=w,
                k_quant_bytes=kq,
                k_scales=ks,
                real_page_table=pt,
                seqlens=sl,
                num_heads=heads,
                topk=topk,
                ctas_per_group=ctas,
                merge_threshold=thresh,
                launcher=fake_launcher,
            )
        assert tracker["min_compute_sms"] == 0
        assert launched == [fake_launcher]

    # 3. Eager cooperative FP8 path records rows * ctas_per_group and rejects oversized live launches.
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        cuda_dev = torch.device("cuda", 0)
        q_c = torch.empty((rows, heads, 128), dtype=torch.uint8, device=cuda_dev)
        w_c = torch.empty((rows, heads), dtype=torch.float32, device=cuda_dev)
        kq_c = torch.empty((pages, 64, 128), dtype=torch.uint8, device=cuda_dev)
        ks_c = torch.empty((pages, 64), dtype=torch.float32, device=cuda_dev)
        pt_c = torch.zeros((rows, pages), dtype=torch.int32, device=cuda_dev)
        sl_c = torch.full((rows,), pages * 64, dtype=torch.int32, device=cuda_dev)

        state["sms"] = 188
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            fused_indexer.run_fused_paged_indexer(
                q_bytes=q_c,
                weights=w_c,
                k_quant_bytes=kq_c,
                k_scales=ks_c,
                real_page_table=pt_c,
                seqlens=sl_c,
                num_heads=heads,
                topk=topk,
                ctas_per_group=128,
                merge_threshold=0,
            )
        assert tracker["min_compute_sms"] == 128
        assert len(launched) == 1

        # Eager path with stale available_sms=188 on a 110-SM live host must still fail closed.
        state["sms"] = 110
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            with pytest.raises(
                ValueError,
                match=r"DSAFusedIndexerKernel requires 188 co-resident SMs.*exposes 110",
            ):
                fused_indexer.run_fused_paged_indexer(
                    q_bytes=q_c,
                    weights=w_c,
                    k_quant_bytes=kq_c,
                    k_scales=ks_c,
                    real_page_table=pt_c,
                    seqlens=sl_c,
                    num_heads=heads,
                    topk=topk,
                    ctas_per_group=188,
                    merge_threshold=0,
                    available_sms=188,
                )
        assert tracker["min_compute_sms"] == 0
        assert launched == []

    # 4. MXFP4 _PreparedFusedMXFP4.__call__ enforces and records coop_required_sms before reset/launch.
    mxfp4_runs: list[object] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(mxfp4, "current_cuda_stream", lambda: 0)
    import b12x._lib.compiler as b12x_compiler

    monkeypatch.setattr(
        b12x_compiler,
        "run_compiled",
        lambda fn, _args: mxfp4_runs.append(fn),
    )
    dummy_state = torch.zeros((4,), dtype=torch.int32)
    dummy_args = tuple([None] * 15)
    prep_coop = mxfp4._PreparedFusedMXFP4(
        launcher="fused_mxfp4",
        args=dummy_args,
        scratch=(dummy_state,),
        owners=(),
        rows=2,
        reset_launcher="reset_mxfp4",
        reset_args=(dummy_state, 2, 2),
        coop_required_sms=188,
    )
    state["sms"] = 188
    mxfp4_runs.clear()
    with track_capture_min_compute_sms() as tracker:
        prep_coop()
    assert tracker["min_compute_sms"] == 188
    assert mxfp4_runs == ["reset_mxfp4", "fused_mxfp4"]

    state["sms"] = 110
    mxfp4_runs.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"DSAFusedIndexerKernel \(MXFP4\) requires 188 co-resident SMs.*exposes 110",
        ):
            prep_coop()
    assert tracker["min_compute_sms"] == 0
    assert mxfp4_runs == []

    # Serial MXFP4 (coop_required_sms=0) runs on 110-SM with min_compute_sms=0.
    prep_serial = mxfp4._PreparedFusedMXFP4(
        launcher="fused_mxfp4_serial",
        args=dummy_args,
        scratch=(dummy_state,),
        owners=(),
        rows=2,
        reset_launcher=None,
        reset_args=(),
        coop_required_sms=0,
    )
    mxfp4_runs.clear()
    with track_capture_min_compute_sms() as tracker:
        prep_serial()
    assert tracker["min_compute_sms"] == 0
    assert mxfp4_runs == ["fused_mxfp4_serial"]

    # 5. MXFP4PreparedState.run enforces ceil(rows * ctas / resident_blocks).
    monkeypatch.setattr(mxfp4_prep, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        mxfp4_prep,
        "run_compiled",
        lambda fn, _args: mxfp4_runs.append(fn),
    )
    fake_state = object.__new__(mxfp4_prep.MXFP4PreparedState)
    fake_state.caps = SimpleNamespace(
        device=torch.device("cuda", 0),
        candidate_topk_blocks=0,
        max_q_rows=2,
    )
    fake_state.multiquery_dense = None
    fake_state.programs = SimpleNamespace(
        reset="prep_reset", fused="prep_fused", sort=None
    )
    fake_state._fused_coop_ctas_per_group = 188
    fake_state._fused_coop_resident_blocks = (
        2  # 2 rows * 188 CTAs / 2 CTAs/SM = 188 SMs.
    )
    fake_binding = SimpleNamespace(
        state=fake_state,
        rows=2,
        args=dummy_args,
        output_indices=dummy_state,
    )

    state["sms"] = 188
    mxfp4_runs.clear()
    with track_capture_min_compute_sms() as tracker:
        fake_state.run(fake_binding)
    assert tracker["min_compute_sms"] == 188
    assert mxfp4_runs == ["prep_reset", "prep_fused"]

    state["sms"] = 110
    mxfp4_runs.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"DSAFusedIndexerKernel \(MXFP4\) requires 188 co-resident SMs.*exposes 110",
        ):
            fake_state.run(fake_binding)
    assert tracker["min_compute_sms"] == 0
    assert mxfp4_runs == []


def test_micro_moe_and_w4a16_small_m_direct_enforce_and_record_min_compute_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.micro import kernel as micro_mod
    from b12x.moe._shared.kernels.w4a16.kernel import (
        direct_launch as w4a16_direct,
        types as w4a16_types,
    )

    state = _mock_active_sms(monkeypatch, initial=188)
    monkeypatch.setattr(micro_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(micro_mod, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(w4a16_direct, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(w4a16_direct.cuda, "CUstream", lambda s: s)

    invocations: list[int] = []

    class _FakeCompiled:
        def __call__(self, *args):
            invocations.append(len(args))

    t_bf16 = torch.empty((1, 16), dtype=torch.bfloat16)
    t_u8 = torch.empty((16,), dtype=torch.uint8)
    t_f32 = torch.empty((16,), dtype=torch.float32)
    t_u32 = torch.empty((16,), dtype=torch.uint32)
    t_i32 = torch.empty((1, 2), dtype=torch.int32)
    t_bar = torch.zeros((1,), dtype=torch.int32)

    def _launch_micro(compiled_fn, grid_x: int, *, cooperative=None):
        micro_mod.MoEMicroKernelBackend.launch(
            compiled_fn,
            x=t_bf16,
            w1_fp4=t_u8,
            w1_blockscale=t_u8,
            w1_alphas=t_f32,
            a1_gscale=t_f32,
            a2_gscale=t_f32,
            inter_fp32=t_u32,
            w2_fp4=t_u8,
            w2_blockscale=t_u8,
            w2_alphas=t_f32,
            topk_ids=t_i32,
            topk_weights=t_f32[:2].view(1, 2),
            out=t_bf16,
            barrier_count=t_bar,
            barrier_epoch=t_bar,
            m=1,
            grid_x=grid_x,
            cooperative=cooperative,
        )

    fused_handle = micro_mod.attach_micro_cooperative_meta(
        _FakeCompiled(), SimpleNamespace(compile_time_phase=0)
    )
    split_handle = micro_mod.attach_micro_cooperative_meta(
        _FakeCompiled(), SimpleNamespace(compile_time_phase=1)
    )

    # 1. Fused micro (phase=0) records 188 on 188-SM and rejects 110-SM before launch.
    state["sms"] = 188
    invocations.clear()
    with track_capture_min_compute_sms() as tracker:
        _launch_micro(fused_handle, 188)
    assert tracker["min_compute_sms"] == 188
    assert len(invocations) == 1

    state["sms"] = 110
    invocations.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"MoEMicroKernelBackend requires 188 co-resident SMs.*exposes 110",
        ):
            _launch_micro(fused_handle, 188)
    assert tracker["min_compute_sms"] == 0
    assert invocations == []

    # 2. Split micro (phase=1 metadata or explicit cooperative=False) bypasses the SM floor.
    for handle, coop_kw in ((split_handle, None), (fused_handle, False)):
        invocations.clear()
        with track_capture_min_compute_sms() as tracker:
            _launch_micro(handle, 256, cooperative=coop_kw)
        assert tracker["min_compute_sms"] == 0
        assert len(invocations) == 1

    # 3. W4A16 small-M direct launch enforces phase=0 and skips non-cooperative phase=1/3.
    direct_fused = w4a16_types._W4A16SmallMDirectLaunch(
        compiled=_FakeCompiled(),
        grid_x=188,
        m=1,
        hidden_size=128,
        intermediate_size=128,
        num_experts=4,
        topk=2,
        activation="silu",
        fast_math=False,
        topk_ids_dtype=torch.int32,
        compile_time_phase=0,
    )
    direct_split = direct_fused._replace(grid_x=256, compile_time_phase=3)

    def _call_direct(launcher):
        w4a16_direct._w4a16_small_m_direct_launch_flat(
            a_input=t_bf16,
            w13_u8=t_u8,
            w13_scale_u8=t_u8,
            w13_global_scale=t_f32,
            w2_global_scale=t_f32,
            inter_u32=t_u32,
            w2_u8=t_u8,
            w2_scale_u8=t_u8,
            topk_ids=t_i32,
            topk_weights=t_f32,
            output=t_bf16,
            barrier_count=t_bar,
            barrier_epoch=t_bar,
            m=1,
            hidden_size=128,
            intermediate_size=128,
            num_experts=4,
            topk=2,
            activation="silu",
            fast_math=False,
            scale_format="e4m3_k16",
            has_swiglu_limit=False,
            swiglu_limit_value=0.0,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            w13_layout="w13",
            stream_int=0,
            launcher=launcher,
        )

    state["sms"] = 188
    invocations.clear()
    with track_capture_min_compute_sms() as tracker:
        _call_direct(direct_fused)
    assert tracker["min_compute_sms"] == 188
    assert len(invocations) == 1

    state["sms"] = 110
    invocations.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"MoEMicroKernelW4A16SmallMDirect requires 188 co-resident SMs.*exposes 110",
        ):
            _call_direct(direct_fused)
    assert tracker["min_compute_sms"] == 0
    assert invocations == []

    invocations.clear()
    with track_capture_min_compute_sms() as tracker:
        _call_direct(direct_split)
    assert tracker["min_compute_sms"] == 0
    assert len(invocations) == 1


def test_dynamic_moe_and_p8_enforce_and_record_min_compute_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.dynamic import kernel as dyn_mod
    from b12x.moe._shared.trellis_codebooks import LUT_E4M3

    state = _mock_active_sms(monkeypatch, initial=188)

    class _Handle:
        pass

    def _make_kernel(
        *,
        w4a8_repacked: bool = False,
        w4a8_n64_repacked: bool = False,
        tile_m: int = 128,
        trellis_codebook: str = LUT_E4M3,
        w4a8_m32_materialized: bool = False,
        external_full_route_plan: bool = False,
        split_phase_launch: int = 0,
        external_materialized_fc1: bool = False,
    ):
        return SimpleNamespace(
            w4a8_repacked=w4a8_repacked,
            w4a8_n64_repacked=w4a8_n64_repacked,
            tile_shape_mnk=(tile_m, 128, 128),
            trellis_codebook=trellis_codebook,
            w4a8_m32_materialized=w4a8_m32_materialized,
            external_full_route_plan=external_full_route_plan,
            split_phase_launch=split_phase_launch,
            external_materialized_fc1=external_materialized_fc1,
            cluster_shape_mn=(1, 1),
        )

    # 1. 1-CTA/SM cooperative dynamic kernel (188 CTAs -> 188 SMs).
    h_1cta = dyn_mod.attach_dynamic_cooperative_meta(_Handle(), _make_kernel())
    state["sms"] = 188
    with track_capture_min_compute_sms() as tracker:
        assert (
            dyn_mod.require_dynamic_min_compute_sms(
                h_1cta,
                max_active_clusters=188,
                reserve_sms=0,
                device=torch.device("cuda", 0),
                stream=0,
            )
            == 188
        )
    assert tracker["min_compute_sms"] == 188

    state["sms"] = 110
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"MoEDynamicKernelBackend requires 188 co-resident SMs.*exposes 110",
        ):
            dyn_mod.require_dynamic_min_compute_sms(
                h_1cta,
                max_active_clusters=188,
                reserve_sms=0,
                device=torch.device("cuda", 0),
                stream=0,
            )
    assert tracker["min_compute_sms"] == 0

    # 2. 2-CTA/SM repacked W4A8 M<=32 dynamic kernel (376 CTAs -> 188 SMs, NOT 376).
    h_2cta = dyn_mod.attach_dynamic_cooperative_meta(
        _Handle(),
        _make_kernel(w4a8_repacked=True, tile_m=32),
    )
    state["sms"] = 188
    with track_capture_min_compute_sms() as tracker:
        assert (
            dyn_mod.require_dynamic_min_compute_sms(
                h_2cta,
                max_active_clusters=376,
                reserve_sms=0,
                device=torch.device("cuda", 0),
                stream=0,
            )
            == 188
        )
    assert tracker["min_compute_sms"] == 188

    # With reserve_sms=28 -> 376 - 56 = 320 CTAs -> 160 SMs.
    with track_capture_min_compute_sms() as tracker:
        assert (
            dyn_mod.require_dynamic_min_compute_sms(
                h_2cta,
                max_active_clusters=376,
                reserve_sms=28,
                device=torch.device("cuda", 0),
                stream=0,
            )
            == 160
        )
    assert tracker["min_compute_sms"] == 160

    state["sms"] = 110
    with pytest.raises(
        ValueError,
        match=r"MoEDynamicKernelBackend requires 188 co-resident SMs.*exposes 110",
    ):
        dyn_mod.require_dynamic_min_compute_sms(
            h_2cta,
            max_active_clusters=376,
            reserve_sms=0,
            device=torch.device("cuda", 0),
            stream=0,
        )

    # 3. External materialized FC1 without full route plan applies the -8 fallback (188 -> 180).
    h_ext_fc1 = dyn_mod.attach_dynamic_cooperative_meta(
        _Handle(),
        _make_kernel(external_materialized_fc1=True),
    )
    state["sms"] = 188
    with track_capture_min_compute_sms() as tracker:
        assert (
            dyn_mod.require_dynamic_min_compute_sms(
                h_ext_fc1,
                max_active_clusters=188,
                reserve_sms=0,
                device=torch.device("cuda", 0),
                stream=0,
            )
            == 180
        )
    assert tracker["min_compute_sms"] == 180

    # Negative reserve_sms (-1) disables the -8 fallback (host already applied reservation).
    with track_capture_min_compute_sms() as tracker:
        assert (
            dyn_mod.require_dynamic_min_compute_sms(
                h_ext_fc1,
                max_active_clusters=160,
                reserve_sms=-1,
                device=torch.device("cuda", 0),
                stream=0,
            )
            == 160
        )
    assert tracker["min_compute_sms"] == 160

    # 4. Non-cooperative dynamic arms (external_full_route_plan, split_phase_launch=2, P8 non-coop)
    #    return 0 and do not enforce or record min_compute_sms.
    h_full_plan = dyn_mod.attach_dynamic_cooperative_meta(
        _Handle(),
        _make_kernel(external_full_route_plan=True, external_materialized_fc1=True),
    )
    h_split2 = dyn_mod.attach_dynamic_cooperative_meta(
        _Handle(),
        _make_kernel(split_phase_launch=2, external_materialized_fc1=True),
    )
    h_p8_noncoop = dyn_mod.attach_dynamic_cooperative_meta(
        _Handle(),
        _make_kernel(external_materialized_fc1=True),
        uses_cooperative_frontend=False,
    )
    state["sms"] = 110
    for handle in (h_full_plan, h_split2, h_p8_noncoop):
        with track_capture_min_compute_sms() as tracker:
            assert (
                dyn_mod.require_dynamic_min_compute_sms(
                    handle,
                    max_active_clusters=188,
                    reserve_sms=0,
                    device=torch.device("cuda", 0),
                    stream=0,
                )
                == 0
            )
        assert tracker["min_compute_sms"] == 0

    # 5. _launch_dynamic_flat enforces require_dynamic_min_compute_sms before launching
    #    control zeroing or the compiled kernel.
    from b12x.moe.fused_moe import _impl as fused_impl

    flat_launches: list[int] = []
    zero_calls: list[int] = []

    class _FakeDynamicCompiled:
        def __call__(self, *args):
            flat_launches.append(len(args))

    fake_dyn_handle = dyn_mod.attach_dynamic_cooperative_meta(
        _FakeDynamicCompiled(),
        _make_kernel(),
    )
    monkeypatch.setattr(
        fused_impl, "_get_dynamic_kernel", lambda *a, **kw: (fake_dyn_handle, 188)
    )
    monkeypatch.setattr(fused_impl, "_get_impl_mac", lambda *a, **kw: 188)
    monkeypatch.setattr(fused_impl, "get_active_sm_count", lambda _dev: 188)
    monkeypatch.setattr(fused_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        fused_impl, "_zero_launch_control", lambda *a: zero_calls.append(len(a))
    )
    monkeypatch.setattr(fused_impl, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)

    def _call_dynamic_flat():
        z_i32 = torch.zeros((4,), dtype=torch.int32)
        z_u8 = torch.zeros((256,), dtype=torch.uint8)
        z_u32 = torch.zeros((64,), dtype=torch.uint32)
        z_f32 = torch.ones((4,), dtype=torch.float32)
        z_bf16 = torch.zeros((1, 128), dtype=torch.bfloat16)
        fused_impl._launch_dynamic_flat(
            packed_a_view=z_u8,
            packed_a_flat=z_u8,
            scale_flat=z_u8,
            materialized_intermediate=z_u32,
            barrier_count=z_i32[:1],
            barrier_epoch=z_i32[:1],
            pair_head=z_i32[:1],
            producers_done_count=z_i32[:1],
            all_work_published=z_i32[:1],
            task_head=z_i32[:1],
            task_tail=z_i32[:1],
            task_ready=z_i32,
            task_expert=z_i32,
            task_m_tile=z_i32,
            task_slice_begin=z_i32,
            task_slice_count=z_i32,
            task_valid_rows=z_i32,
            tile_write_count=z_i32,
            row_counts=z_i32,
            expert_write_rows=z_i32,
            expert_tile_base=z_i32,
            input_gs=z_f32,
            down_input_scale=z_f32,
            token_map=z_i32,
            token_weights=z_f32,
            w13_fp4=z_u8,
            w13_sf=z_u8,
            down_fp4=z_u8,
            down_sf=z_u8,
            sfb_w13_mx=z_u8,
            sfb_down_mx=z_u8,
            w13_residual=z_u8,
            down_residual=z_u8,
            w13_rp=z_u32,
            w13_sfb_rp=z_u32,
            down_rp=z_u32,
            down_sfb_rp=z_u32,
            w1_alpha=z_f32,
            w2_alpha=z_f32,
            a=z_bf16,
            flat_ids=z_i32[:2],
            flat_weights=z_f32[:2],
            scatter_output=z_bf16,
            E=4,
            m=1,
            k=128,
            n=128,
            num_topk=2,
            routed_rows=2,
            max_rows=2,
            physical_tiles_capacity=4,
            task_capacity=4,
            topk_ids_are_i32=True,
            fast_math=False,
            activation="silu",
            quant_mode="nvfp4",
            w4a8_repacked=False,
            w4a8_n64_repacked=False,
            nvfp4_materialize_intermediate=False,
            csf_inline_scales=False,
            share_input_across_experts=False,
            deterministic_output=False,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            external_route_plan_requested=False,
            policy_max_active_clusters=0,
            volatile_launch_state=True,
            planned_tile_m=128,
            planned_direct_routing=False,
            planned_num_tokens=1,
            reserve_sms=0,
        )

    state["sms"] = 188
    flat_launches.clear()
    zero_calls.clear()
    with track_capture_min_compute_sms() as tracker:
        _call_dynamic_flat()
    assert tracker["min_compute_sms"] == 188
    assert len(flat_launches) == 1
    assert len(zero_calls) == 1

    state["sms"] = 110
    flat_launches.clear()
    zero_calls.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"MoEDynamicKernelBackend requires 188 co-resident SMs.*exposes 110",
        ):
            _call_dynamic_flat()
    assert tracker["min_compute_sms"] == 0
    assert flat_launches == []
    assert zero_calls == []


def test_prefill_128x256_streamk_enforces_and_records_min_compute_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.dense_gemm import (
        _prefill_128x256 as p128,
        compile as dense_compile,
    )

    state = _mock_active_sms(monkeypatch, initial=188)

    # 1. Scoped helper enforcement & clampable capture recording (min_compute_sms=1,
    #    not full export-host sm_count=188, so smaller-SM SKUs clamp cleanly).
    with track_capture_min_compute_sms() as tracker:
        with p128.streamk_launch_sm_scope(
            188,
            device=torch.device("cuda", 0),
            stream=0,
        ) as req:
            assert req == 188
    assert tracker["min_compute_sms"] == 1

    state["sms"] = 110
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError,
            match=r"Prefill128x256Mxfp8Kernel \(Stream-K\) requires 188 co-resident SMs.*exposes 110",
        ):
            with p128.streamk_launch_sm_scope(
                188,
                device=torch.device("cuda", 0),
                stream=0,
            ):
                pass
    assert tracker["min_compute_sms"] == 0

    # 2. _get_compiled_prefill_128x256_swiglu_quant tensor_api runs cooperative
    #    clampable Stream-K when active_sms >= sm_count (recording floor 1) and
    #    falls back cleanly to pure DP (max_sk_slots == 0) when active_sms < sm_count.
    launched_slots: list[int] = []

    def _fake_compile(*_args, **_kwargs):
        def _run(*c_args):
            # Signature: (*ptrs, m, a_row_stride, max_sk_slots, resolved_stream)
            launched_slots.append(int(c_args[-2]))

        return _run

    monkeypatch.setattr(dense_compile, "b12x_compile", _fake_compile)
    monkeypatch.setattr(dense_compile, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dense_compile, "cuda_stream_from_int_or_current", lambda _s: 0)
    monkeypatch.setattr(dense_compile, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(
        dense_compile,
        "prefill_128x256_pdl_enabled",
        lambda _dev=None: False,
    )
    monkeypatch.setattr(
        dense_compile,
        "_cached_alpha_one",
        lambda _dev: torch.ones((1,), dtype=torch.float32),
    )
    dense_compile._get_compiled_prefill_128x256_swiglu_quant.cache_clear()
    try:
        api = dense_compile._get_compiled_prefill_128x256_swiglu_quant(
            n_half=256,
            k=512,
            sm_count=188,
            use_streamk=True,
        )
        m = 128  # 1 * 2 = 2 tiles -> rem_tiles = 2 on sm_count=188.
        a = torch.empty((m, 512), dtype=torch.uint8)
        b = torch.empty((512, 512), dtype=torch.uint8)
        sfa = torch.empty((m, 16), dtype=torch.uint8)
        sfb = torch.empty((512, 16), dtype=torch.uint8)
        qv = torch.empty((m, 256), dtype=torch.uint8)
        qsm = torch.empty((m, 8), dtype=torch.uint8)
        ws_bytes = p128.streamk_required_bytes(m, 256, 1, 512, 188, tile_n=128)
        assert ws_bytes > 0
        ws = torch.empty((ws_bytes,), dtype=torch.uint8)

        # Track get_active_sm_count probes (no duplicate probe on Stream-K, zero on pure DP).
        probe_count = 0
        orig_get_active = device_utils.get_active_sm_count

        def _counting_get_active(dev=None, stream=None, available_sms=None):
            nonlocal probe_count
            if available_sms is None:
                probe_count += 1
            return orig_get_active(dev, stream=stream, available_sms=available_sms)

        monkeypatch.setattr(device_utils, "get_active_sm_count", _counting_get_active)

        # With Stream-K workspace on 188-SM host -> launches Stream-K with clampable floor 1.
        state["sms"] = 188
        probe_count = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a, b, sfa, sfb, qv, qsm, streamk_workspace_gpu=ws)
        assert probe_count == 1
        assert tracker["min_compute_sms"] == 1
        assert launched_slots == [2]

        # With Stream-K workspace on 110-SM host -> cleanly falls back to pure DP (max_sk_slots == 0).
        state["sms"] = 110
        probe_count = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a, b, sfa, sfb, qv, qsm, streamk_workspace_gpu=ws)
        assert probe_count == 1
        assert tracker["min_compute_sms"] == 0
        assert launched_slots == [0]

        # Without Stream-K workspace (pure DP, max_sk_slots == 0) -> zero SM driver probes.
        probe_count = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a, b, sfa, sfb, qv, qsm, streamk_workspace_gpu=None)
        assert probe_count == 0
        assert tracker["min_compute_sms"] == 0
        assert launched_slots == [0]

        # Full-wave shape (94 * 2 = 188 tiles on 188 SMs -> rem_tiles == 0) WITH
        # workspace supplied -> zero SM driver probes and pure DP.
        m_full = 12032
        a_full = torch.empty((m_full, 512), dtype=torch.uint8)
        sfa_full = torch.empty((m_full, 16), dtype=torch.uint8)
        qv_full = torch.empty((m_full, 256), dtype=torch.uint8)
        qsm_full = torch.empty((m_full, 8), dtype=torch.uint8)
        assert p128.streamk_rem_tiles(m_full, 256, 1, 512, 188, tile_n=128) == 0
        probe_count = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a_full, b, sfa_full, sfb, qv_full, qsm_full, streamk_workspace_gpu=ws)
        assert probe_count == 0
        assert tracker["min_compute_sms"] == 0
        assert launched_slots == [0]
    finally:
        dense_compile._get_compiled_prefill_128x256_swiglu_quant.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_green_context_rejects_oversized_spin_barrier_and_tracks_capture() -> (
    None
):
    """Real SM120 Green Context rejects full-GPU cooperative fused_indexer & micro MoE before launch."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x.attention.dsa_indexer import fused_indexer
    from b12x.moe._shared.kernels.micro.kernel import MoEMicroKernelBackend
    from b12x.moe.fused_moe import _impl as fused_impl

    device = torch.device("cuda", 0)
    full_sms = get_num_sm(device)
    if full_sms < 64:
        pytest.skip(
            f"requires >= 64 SMs to split a smaller Green Context, got {full_sms}"
        )

    streams, resources = split_device_green_ctx_by_sm_count(device, [32])
    small_stream = streams[0]
    small_sms = int(resources[0].sm.smCount)
    assert 8 <= small_sms < full_sms

    # 1. Micro MoE compiled for full_sms records min_compute_sms=full_sms on primary stream
    #    and fails closed before launch inside the smaller Green Context stream.
    m, k, n, num_experts, topk = 1, 5120, 1024, 16, 8
    compiled_micro, full_grid_x = fused_impl._get_micro_kernel(
        num_experts,
        m,
        k,
        n,
        topk,
        topk_ids_dtype=torch.int32,
        fast_math=False,
        share_input_across_experts=True,
        share_expert_scales=True,
        single_token=True,
        activation="silu",
        device=device,
        quant_mode="nvfp4",
        reserve_sms=0,
    )
    assert full_grid_x > small_sms

    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    w1_fp4 = torch.zeros((num_experts, 2 * n, k // 2), dtype=torch.uint8, device=device)
    w1_bs = torch.full(
        (num_experts, 2 * n, k // 16), 0x38, dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.zeros((num_experts, k, n // 2), dtype=torch.uint8, device=device)
    w2_bs = torch.full(
        (num_experts, k, n // 16), 0x38, dtype=torch.uint8, device=device
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    topk_ids = torch.arange(topk, dtype=torch.int32, device=device).view(m, topk)
    topk_weights = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=device)
    inter = torch.empty((m * topk * n,), dtype=torch.uint32, device=device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    b_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
    b_ep = torch.zeros((1,), dtype=torch.int32, device=device)

    with track_capture_min_compute_sms() as tracker:
        MoEMicroKernelBackend.launch(
            compiled_micro,
            x=x,
            w1_fp4=w1_fp4,
            w1_blockscale=w1_bs,
            w1_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            inter_fp32=inter,
            w2_fp4=w2_fp4,
            w2_blockscale=w2_bs,
            w2_alphas=ones,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            out=out,
            barrier_count=b_cnt,
            barrier_epoch=b_ep,
            m=m,
            grid_x=full_grid_x,
        )
    torch.cuda.synchronize(device)
    assert tracker["min_compute_sms"] == full_grid_x

    with torch.cuda.stream(small_stream):
        with track_capture_min_compute_sms() as tracker:
            with pytest.raises(
                ValueError,
                match=rf"MoEMicroKernelBackend requires {full_grid_x} co-resident SMs.*exposes {small_sms}",
            ):
                MoEMicroKernelBackend.launch(
                    compiled_micro,
                    x=x,
                    w1_fp4=w1_fp4,
                    w1_blockscale=w1_bs,
                    w1_alphas=ones,
                    a1_gscale=ones,
                    a2_gscale=ones,
                    inter_fp32=inter,
                    w2_fp4=w2_fp4,
                    w2_blockscale=w2_bs,
                    w2_alphas=ones,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    out=out,
                    barrier_count=b_cnt,
                    barrier_epoch=b_ep,
                    m=m,
                    grid_x=full_grid_x,
                )
        assert tracker["min_compute_sms"] == 0

    # 2. Cooperative FP8 fused_indexer records rows * ctas_per_group on primary stream.
    rows, heads, idx_topk, pages = 1, 32, 512, max(64, full_sms)
    q_fp8 = torch.zeros((rows, heads, 128), dtype=torch.uint8, device=device)
    weights = torch.ones((rows, heads), dtype=torch.float32, device=device)
    k_fp8 = torch.zeros((pages, 64, 128), dtype=torch.uint8, device=device)
    k_scales = torch.ones((pages, 64), dtype=torch.float32, device=device)
    pt = torch.arange(pages, dtype=torch.int32, device=device).view(rows, pages)
    seqlens = torch.full((rows,), pages * 64, dtype=torch.int32, device=device)

    with track_capture_min_compute_sms() as tracker:
        fused_indexer.run_fused_paged_indexer(
            q_bytes=q_fp8,
            weights=weights,
            k_quant_bytes=k_fp8,
            k_scales=k_scales,
            real_page_table=pt,
            seqlens=seqlens,
            num_heads=heads,
            topk=idx_topk,
            ctas_per_group=full_sms,
            merge_threshold=0,
        )
    torch.cuda.synchronize(device)
    assert tracker["min_compute_sms"] == full_sms

    # Replaying a prepared full-SM cooperative launcher inside small_stream fails closed before launch.
    with torch.cuda.stream(small_stream):
        with track_capture_min_compute_sms() as tracker:
            with pytest.raises(
                ValueError,
                match=rf"DSAFusedIndexerKernel requires {full_sms} co-resident SMs.*exposes {small_sms}",
            ):
                fused_indexer.run_fused_paged_indexer(
                    q_bytes=q_fp8,
                    weights=weights,
                    k_quant_bytes=k_fp8,
                    k_scales=k_scales,
                    real_page_table=pt,
                    seqlens=seqlens,
                    num_heads=heads,
                    topk=idx_topk,
                    ctas_per_group=full_sms,
                    merge_threshold=0,
                    launcher=object(),
                )
        assert tracker["min_compute_sms"] == 0


def test_limit_active_sm_count_caps_device_preparation_and_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import (
        active_sm_count_limit,
        effective_cooperative_sms,
        get_active_sm_count,
        get_visible_sm_count,
        limit_active_sm_count,
    )
    from b12x.norm.mhc import _split_lagged
    from b12x.preparation import _cache as prep_cache, device as prep_device

    props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        name="NVIDIA GB10",
        uuid="GPU-00000000-0000-0000-0000-000000000000",
        shared_memory_per_block_optin=101376,
        shared_memory_per_multiprocessor=101376,
    )
    offline_active = {"flag": False}
    monkeypatch.setattr(
        device_utils, "_offline_compile_active", lambda: offline_active["flag"]
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "NVIDIA GB10")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    monkeypatch.setattr(prep_device, "_DEVICE_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_UUID_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_L2_CACHE_SIZE_CACHE", {})

    # Validation rejects non-positive ints, bools, and non-CUDA devices.
    for bad in (0, -2, True, False):
        with pytest.raises(ValueError, match="max_sms"):
            with limit_active_sm_count(bad, device=0):
                pass
    with pytest.raises(ValueError, match="CUDA device"):
        with limit_active_sm_count(46, device="cpu"):
            pass

    # None is a no-op.
    assert active_sm_count_limit(0) is None
    with limit_active_sm_count(None, device=0) as eff:
        assert eff is None
        assert get_active_sm_count(0) == 48

    # Per-device cap on ordinal 0 leaves ordinal 1 uncapped; nested scopes compose via min.
    with limit_active_sm_count(46, device=0) as outer:
        assert outer == 46
        assert active_sm_count_limit(0) == 46
        assert active_sm_count_limit(1) is None
        assert get_active_sm_count(0) == 46
        assert get_active_sm_count(1) == 48
        assert get_visible_sm_count(0) == 46
        assert get_visible_sm_count(1) == 48
        assert effective_cooperative_sms(0, reserve_sms=4) == 42
        assert _split_lagged._available_sm_count(0) == 46
        assert _split_lagged._available_sm_count(1) == 48

        # Pure-Python SM budgets remain active even when _offline_compile_active() is True.
        offline_active["flag"] = True
        try:
            assert get_active_sm_count(0) == 46
            assert get_visible_sm_count(0) == 46
        finally:
            offline_active["flag"] = False

        # Physical get_num_sm stays 48 while detect_device and cache_identity reflect 46.
        assert device_utils.get_num_sm(torch.device("cuda", 0)) == 48
        detected_capped = prep_device.detect_device(0)
        assert detected_capped.identity.sm_count == 46
        assert detected_capped.physical_sm_count == 48
        assert prep_cache.cache_identity({"k": "v"}, 0)["sm_count"] == 46
        assert prep_cache.cache_identity({"k": "v"}, 1)["sm_count"] == 48

        # require_min_compute_sms enforces the 46-SM cap.
        with track_capture_min_compute_sms() as tracker:
            require_min_compute_sms(46, device=0, owner="gb10-test")
        assert tracker["min_compute_sms"] == 46
        with pytest.raises(
            ValueError, match=r"requires 48 co-resident SMs.*exposes 46"
        ):
            require_min_compute_sms(48, device=0, owner="gb10-test")

        # Monotonic nesting: loosening to 47 keeps 46; tightening to 40 narrows to 40.
        with limit_active_sm_count(47, device=0) as looser:
            assert looser == 46
            assert get_active_sm_count(0) == 46
        with limit_active_sm_count(40) as tighter:
            assert tighter == 40
            assert get_active_sm_count(0) == 40
            assert get_active_sm_count(1) == 40

        # Nesting device=None inside a tighter per-device cap yields consistently.
        with limit_active_sm_count(40, device=0):
            with limit_active_sm_count(None) as noop_nested:
                assert noop_nested == 40
            with limit_active_sm_count(46) as looser_global:
                assert looser_global == 40
        assert get_active_sm_count(0) == 46
        assert get_active_sm_count(1) == 48

    # Restored after exit and after exceptions.
    assert active_sm_count_limit(0) is None
    assert get_active_sm_count(0) == 48
    detected_uncapped = prep_device.detect_device(0)
    assert detected_uncapped.identity.sm_count == 48
    assert detected_uncapped.physical_sm_count == 48
    assert prep_device.detect_device(-1).ordinal is None
    assert prep_cache.cache_identity({"k": "v"}, 0)["sm_count"] == 48

    with pytest.raises(RuntimeError, match="boom"):
        with limit_active_sm_count(46, device=0):
            assert get_active_sm_count(0) == 46
            raise RuntimeError("boom")
    assert active_sm_count_limit(0) is None
    assert get_active_sm_count(0) == 48


def test_dsmem_and_offline_worker_parity_under_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import subprocess
    import sys

    from b12x._lib.utils import dsmem
    from b12x._lib.utils.device import limit_active_sm_count

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(dsmem, "_stream_green_ctx_sm_count", lambda *_a, **_kw: None)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _d: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # 1. SM121 GB10 (48 -> 46 SMs): capping triggers partitioned single-wave DSMEM mode
    # and drops occupancy/wave limits consistently with a real 46-SM Green Context.
    gb10_props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        shared_memory_per_multiprocessor=101376,
        regs_per_multiprocessor=65536,
    )
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d: 121)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _d: 121)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: gb10_props)

    assert dsmem.get_active_sm_count(0) == 48
    assert dsmem.sm120_dsmem_context_key(0) == (True, 48)
    assert dsmem.sm120_dsmem_auto_requires_single_wave(0) is False
    assert dsmem.sm120_dsmem_occupancy_ok(0, n_blocks=24, num_splits=4) is True
    assert (
        dsmem.sm120_dsmem_auto_enabled(0, n_blocks=24, split_k=4, warps=4, max_rows=8)
        is True
    )

    with limit_active_sm_count(46, device=0):
        parent_gb10 = {
            "active_sms": dsmem.get_active_sm_count(0),
            "context_key": list(dsmem.sm120_dsmem_context_key(0)),
            "single_wave": dsmem.sm120_dsmem_auto_requires_single_wave(0),
            "occ_24_sk4": dsmem.sm120_dsmem_occupancy_ok(0, n_blocks=24, num_splits=4),
            "auto_22_sk4": dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=22, split_k=4, warps=4, max_rows=8
            ),
            "auto_24_sk4": dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=24, split_k=4, warps=4, max_rows=8
            ),
        }
    assert parent_gb10 == {
        "active_sms": 46,
        "context_key": [True, 46],
        "single_wave": True,
        "occ_24_sk4": False,
        "auto_22_sk4": True,
        "auto_24_sk4": False,
    }

    # 2. SM120 (188 -> 180 SMs): n_blocks=92, split_k=4 crosses single-wave cluster cap (94 -> 90).
    sm120_props = SimpleNamespace(
        major=12,
        minor=0,
        multi_processor_count=188,
        shared_memory_per_multiprocessor=101376,
        regs_per_multiprocessor=65536,
    )
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d: 120)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _d: 120)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: sm120_props)

    assert (
        dsmem.sm120_dsmem_auto_enabled(0, n_blocks=92, split_k=4, warps=4, max_rows=8)
        is True
    )
    with limit_active_sm_count(180, device=0):
        assert dsmem.sm120_dsmem_context_key(0) == (True, 180)
        assert (
            dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=92, split_k=4, warps=4, max_rows=8
            )
            is False
        )
        assert (
            dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=90, split_k=4, warps=4, max_rows=8
            )
            is True
        )

    # 3. Verify offline CompilePool worker initialized with sm_count=46, physical_sm_count=48
    # matches every parent DSMEM, device, and compiler arch decision on SM121.
    pytest.importorskip("triton")
    probe_code = """
import json, multiprocessing, os, torch
os.environ["B12X_TC_GEMV_DSMEM_SPLIT"] = "1"
from b12x._lib import compile_pool, compiler
from b12x._lib.utils import device as device_utils, dsmem
from b12x.preparation import detect_device

activity = multiprocessing.Array("q", (0, 0), lock=False)
compile_pool._initialize_worker(
    0, (12, 1), "GPU-00000000-0000-0000-0000-000000000000", "NVIDIA GB10",
    46, 101376, 101376, activity, (), 48,
)
det = detect_device(0)
out = {
    "arch_key": [compiler._device_arch_key(0)[0], list(compiler._device_arch_key(0)[1]), compiler._device_arch_key(0)[2]],
    "num_sm": device_utils.get_num_sm(torch.device("cuda", 0)),
    "dev_active": device_utils.get_active_sm_count(0),
    "dev_visible": device_utils.get_visible_sm_count(0),
    "limit_none": device_utils.active_sm_count_limit(None),
    "limit_0": device_utils.active_sm_count_limit(0),
    "clamp_none": device_utils.clamp_sm_count(None, 48),
    "det_sm": det.identity.sm_count,
    "det_phys": det.physical_sm_count,
    "dsmem": {
        "active_sms": dsmem.get_active_sm_count(0),
        "context_key": list(dsmem.sm120_dsmem_context_key(0)),
        "single_wave": dsmem.sm120_dsmem_auto_requires_single_wave(0),
        "occ_24_sk4": dsmem.sm120_dsmem_occupancy_ok(0, n_blocks=24, num_splits=4),
        "auto_22_sk4": dsmem.sm120_dsmem_auto_enabled(0, n_blocks=22, split_k=4, warps=4, max_rows=8),
        "auto_24_sk4": dsmem.sm120_dsmem_auto_enabled(0, n_blocks=24, split_k=4, warps=4, max_rows=8),
    },
}
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        check=True,
        capture_output=True,
        text=True,
    )
    worker_gb10 = json.loads(proc.stdout.strip().splitlines()[-1])
    assert worker_gb10["arch_key"] == ["cuda", [12, 1], 46]
    assert worker_gb10["num_sm"] == 48
    assert worker_gb10["dev_active"] == 46
    assert worker_gb10["dev_visible"] == 46
    assert worker_gb10["limit_none"] == 46
    assert worker_gb10["limit_0"] == 46
    assert worker_gb10["clamp_none"] == 46
    assert worker_gb10["det_sm"] == 46
    assert worker_gb10["det_phys"] == 48
    assert worker_gb10["dsmem"] == parent_gb10


def test_lazy_sessions_reused_across_uncapped_and_capped_prepare_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.preparation import session as session_mod
    from b12x.preparation.device import DetectedDevice, DeviceIdentity

    base_identity = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="NVIDIA GB10",
    )
    uncapped_det = DetectedDevice(
        ordinal=0, identity=base_identity, physical_sm_count=48
    )
    capped_det = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 1),
            sm_count=46,
            product_name="NVIDIA GB10",
        ),
        physical_sm_count=48,
    )

    monkeypatch.setattr(session_mod, "_LAZY_SESSIONS", {})
    monkeypatch.setattr(
        session_mod,
        "detect_device",
        lambda _dev: (
            capped_det if device_utils.active_sm_count_limit(0) == 46 else uncapped_det
        ),
    )

    created: list[SimpleNamespace] = []

    class _FakeLazySession:
        def __init__(self, *, device, **_kw):
            self.device = device
            self.state = "OPEN"
            self._job = None
            created.append(self)

        def prepare(self, requests, **_kw):
            for req in requests:
                req.plan._prepared = self.device.identity.sm_count

    monkeypatch.setattr(session_mod, "PreparationSession", _FakeLazySession)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _fake_request():
        leaf = SimpleNamespace(_device=0, query=None)
        plan = SimpleNamespace(
            component_id="test",
            _device=0,
            _prepared=None,
            query=None,
            variants={"default": leaf},
        )
        return SimpleNamespace(plan=plan, name="req")

    r1 = _fake_request()
    assert session_mod.prepare_default(r1) == 48
    with limit_active_sm_count(46, device=0):
        r2 = _fake_request()
        assert session_mod.prepare_default(r2) == 46
    r3 = _fake_request()
    assert session_mod.prepare_default(r3) == 48
    with limit_active_sm_count(46, device=0):
        r4 = _fake_request()
        assert session_mod.prepare_default(r4) == 46

    # Alternating uncapped <-> capped reuses both lazy sessions instead of recreating.
    assert len(created) == 2
    assert set(session_mod._LAZY_SESSIONS.keys()) == {0, (0, 46)}


def test_dense_gemm_preparation_respects_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x._lib.dense_gemm import preparation as dense_prep
    from b12x._lib.utils.device import limit_active_sm_count

    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        a = torch.empty((4096, 2048, 1), dtype=torch.float8_e4m3fn, device=dev)
        sfa = torch.empty((4096, 64, 1), dtype=torch.uint8, device=dev)
        b = torch.empty((2048, 2048, 1), dtype=torch.float8_e4m3fn, device=dev)
        sfb = torch.empty((2048, 64, 1), dtype=torch.uint8, device=dev)

        uncapped = dense_prep._lower_dense_gemm(
            (a, sfa),
            (b, sfb),
            ab_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            sf_vec_size=32,
            c_dtype="bfloat16",
        )
        assert uncapped.sm_count == 48

        with limit_active_sm_count(46, device=dev):
            capped = dense_prep._lower_dense_gemm(
                (a, sfa),
                (b, sfb),
                ab_dtype="float8_e4m3fn",
                sf_dtype="float8_e8m0fnu",
                sf_vec_size=32,
                c_dtype="bfloat16",
            )
            assert capped.sm_count == 46


def test_get_max_active_clusters_clamps_under_sm_limit_and_green_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_max_active_clusters clamps dynamically under limit_active_sm_count and Green Contexts."""
    from b12x._lib.dense_gemm.config import _max_active_clusters_for
    from b12x._lib.utils.device import get_max_active_clusters, limit_active_sm_count

    probe_calls: list[int] = []

    class _FakeHwInfo:
        def get_max_active_clusters(self, cluster_size: int) -> int:
            probe_calls.append(cluster_size)
            return {2: 94, 4: 47}[cluster_size]

    fake_hw = _FakeHwInfo()
    green_sms: list[int | None] = [None]
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: green_sms[0]
    )
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 188)
    monkeypatch.setattr(device_utils, "get_hardware_info", lambda: fake_hw)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # Uncapped 188-SM device: cluster_size=1 avoids HardwareInfo, cluster_size=4 returns 47.
    assert get_max_active_clusters(1) == 188
    assert get_max_active_clusters(4) == 47
    assert probe_calls == [4]

    # Capping to 170 SMs (e.g. RTX 5090 target on a 188-SM host) clamps cluster_size=4
    # to 170 // 4 = 42 clusters (168 <= 170 SMs) rather than returning stale cached 47 (188 SMs).
    with limit_active_sm_count(170, device=0):
        assert get_max_active_clusters(1) == 170
        assert get_max_active_clusters(2) == 85
        assert get_max_active_clusters(4) == 42
        # Tighter nested cap composes monotonically (164 // 4 = 41 clusters = 164 SMs).
        with limit_active_sm_count(164, device=0):
            assert get_max_active_clusters(1) == 164
            assert get_max_active_clusters(4) == 41
        assert get_max_active_clusters(4) == 42

    # Exiting the scope cleanly restores unpartitioned hardware limits with cached hw probes.
    assert get_max_active_clusters(1) == 188
    assert get_max_active_clusters(4) == 47
    assert probe_calls == [4, 2]

    # A cap above physical SM count never exceeds hardware capability.
    with limit_active_sm_count(200, device=0):
        assert get_max_active_clusters(1) == 188
        assert get_max_active_clusters(4) == 47

    # A cap smaller than cluster_size truthfully reports 0 active clusters.
    with limit_active_sm_count(2, device=0):
        assert get_max_active_clusters(1) == 2
        assert get_max_active_clusters(4) == 0

    # Active Green Context partition clamps even without limit_active_sm_count,
    # and composes via min with a tighter limit_active_sm_count.
    green_sms[0] = 180
    assert get_max_active_clusters(1) == 180
    assert get_max_active_clusters(4) == 45
    with limit_active_sm_count(164, device=0):
        assert get_max_active_clusters(1) == 164
        assert get_max_active_clusters(4) == 41
    green_sms[0] = None

    # _max_active_clusters_for must divide explicit sm_count by cluster_size (not compare clusters to SMs).
    assert _max_active_clusters_for((1, 1), 170) == 170
    assert _max_active_clusters_for((2, 2), 170) == 42
    assert _max_active_clusters_for((2, 2), 164) == 41
    assert _max_active_clusters_for((2, 2), 200) == 47

    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            get_max_active_clusters(bad)


@pytest.mark.parametrize("ordinal", [0, 1])
def test_get_max_active_clusters_respects_offline_compile_ordinal_pin(
    monkeypatch: pytest.MonkeyPatch, ordinal: int
) -> None:
    """Offline CompilePool workers resolve pinned SM caps for get_max_active_clusters."""
    import b12x._lib.compiler as compiler_mod
    from b12x._lib.utils.device import get_max_active_clusters, limit_active_sm_count

    class _FakeHwInfo:
        def get_max_active_clusters(self, cluster_size: int) -> int:
            return 47 if cluster_size == 4 else 188

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "current_device", lambda: pytest.fail("offline CUDA lookup")
    )
    monkeypatch.setattr(compiler_mod, "_OFFLINE_COMPILE_DEVICE_ORDINAL", ordinal)
    monkeypatch.setattr(device_utils, "_num_sm_cache", {ordinal: 188, 1 - ordinal: 48})
    monkeypatch.setattr(device_utils, "get_hardware_info", lambda: _FakeHwInfo())

    assert get_max_active_clusters(1) == 188
    with limit_active_sm_count(170, device=ordinal):
        assert get_max_active_clusters(1) == 170
        assert get_max_active_clusters(1, "cuda") == 170
        assert get_max_active_clusters(1, 1 - ordinal) == 48
        assert get_max_active_clusters(4) == 42


def test_get_max_active_clusters_uses_target_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import get_max_active_clusters, limit_active_sm_count

    def green_sms(ordinal, *, stream=None):
        return {(1, None): 64, (1, 17): 123}.get((ordinal, stream))

    current = 0
    sms = {0: 48, 1: 188}

    @contextmanager
    def device_scope(ordinal):
        nonlocal current
        previous, current = current, ordinal
        try:
            yield
        finally:
            current = previous

    def hardware_info(device_id=0):
        assert device_id == current
        return SimpleNamespace(
            device_id=device_id,
            get_max_active_clusters=lambda size: sms[device_id] // size,
        )

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "device", device_scope)
    monkeypatch.setattr(device_utils, "_num_sm_cache", sms)
    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", green_sms)
    monkeypatch.setattr(device_utils, "_hardware_info_cache", None)
    monkeypatch.setattr(device_utils, "_MAX_ACTIVE_CLUSTERS_CACHE", (None, {}))
    monkeypatch.setattr(device_utils.cutlass.utils, "HardwareInfo", hardware_info)

    with limit_active_sm_count(40, device=0):
        assert get_max_active_clusters(1) == 40
        assert get_max_active_clusters(1, device=1) == 64
        assert get_max_active_clusters(1, "cuda:1", stream=0) == 188
        assert get_max_active_clusters(1, torch.device("cuda:1"), stream=17) == 123
        assert get_max_active_clusters(4) == 10
        assert get_max_active_clusters(4, device=1, stream=17) == 30
        assert get_max_active_clusters(4, device=1, stream=0) == 47
        with limit_active_sm_count(99, device=1):
            assert get_max_active_clusters(1, device=1, stream=17) == 99
            assert get_max_active_clusters(4, device=1, stream=17) == 24
    assert get_max_active_clusters(4) == 12
    with pytest.raises(ValueError, match="CUDA device"):
        get_max_active_clusters(1, device="cpu")


def test_moe_mac_uses_only_the_launch_partition_on_misses_and_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe.fused_moe import _impl

    probes = []

    def green_sms(ordinal, *, stream=None):
        probes.append((ordinal, stream))
        return 64 if ordinal == 0 and stream is None else None

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(device_utils, "_num_sm_cache", {0: 188, 1: 188})
    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", green_sms)
    monkeypatch.setattr(_impl, "_MAC_CACHE", {})
    monkeypatch.delenv("B12X_MICRO_MAX_ACTIVE_CLUSTERS", raising=False)
    monkeypatch.setenv("B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS", "160")
    other = torch.device("cuda:1")

    with device_utils.limit_active_sm_count(40, device=0):
        assert _impl._get_impl_mac("micro", device=other) == 188
        assert _impl._get_impl_mac("micro") == 40
    # Stream 0 is unpartitioned even though the current stream only has 64 SMs.
    assert _impl._get_impl_mac("dynamic", stream=0) == 160
    assert _impl._get_impl_mac("dynamic") == 64
    assert probes == [(1, None), (0, None), (0, 0), (0, None)]

    # Hits need one active-SM probe for the cache key, not a second cluster query.
    probes.clear()
    assert _impl._get_impl_mac("micro", device=other) == 188
    assert _impl._get_impl_mac("dynamic", stream=0) == 160
    assert _impl._get_impl_mac("dynamic") == 64
    assert probes == [(1, None), (0, 0), (0, None)]


def test_micro_moe_default_grid_uses_configured_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.micro.kernel import MoEMicroKernelBackend

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(device_utils, "_num_sm_cache", {0: 188, 1: 188})
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *a, **kw: None
    )
    kernel = MoEMicroKernelBackend(16, (64, 128), 1, single_token=True)
    with device_utils.limit_active_sm_count(40, device=0):
        kernel.configure(1, 5120, 1024, 8, 16, device=torch.device("cuda:1"))
        assert kernel.grid_x == 188
        kernel.configure(1, 5120, 1024, 8, 16, device=torch.device("cuda:0"))
        assert kernel.grid_x == 40


@pytest.mark.parametrize("limits", [(164, None), (None, 164)])
def test_mxfp6_tma_cache_separates_compiled_grid_widths(
    monkeypatch: pytest.MonkeyPatch, limits: tuple[int | None, int | None]
) -> None:
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, program_keys
    from b12x._lib.dense_gemm import preparation as dense_prep
    from b12x.quantization import mxfp6
    from b12x.quantization.mxfp6._preparation import compile_mxfp6_dense

    grids = []

    def compile_kernel(kernel, x, gs, packed, scales, mac, stream, *, compile_spec):
        grids.append(mac)
        return DeferredCuTeKernel(ProgramKey("cute", compile_spec.hash_key), (mac,))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(device_utils, "_num_sm_cache", {0: 188})
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *a, **kw: None
    )
    monkeypatch.setattr(mxfp6, "_KERNEL_CACHE_FP6", {})
    monkeypatch.setattr(mxfp6, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mxfp6, "b12x_compile", compile_kernel)
    monkeypatch.setattr(dense_prep, "_compile_dense_lowering", lambda *_args: {})

    query = dict(
        max_tokens=32,
        in_features=256,
        out_features=256,
        weight_format="e3m2",
        activation_format="e3m2",
        weight_storage="expanded",
        global_scale_kind="multiplier",
        output_mode="functional",
        per_row_global_scale=False,
    )
    launches = {}
    for limit in limits:
        with device_utils.limit_active_sm_count(limit, device=0):
            prepared = compile_mxfp6_dense(query, {}, 0, limit or 188)
            launches[limit] = prepared.quantize
            direct = mxfp6.compile_bf16_to_fp6_tma(128, 256, emit="bytes")
            assert direct is prepared.quantize

    assert program_keys(launches[164]) != program_keys(launches[None])
    assert mxfp6.compile_bf16_to_fp6_tma(128, 256, emit="bytes") is launches[None]
    with device_utils.limit_active_sm_count(164, device=0):
        assert mxfp6.compile_bf16_to_fp6_tma(128, 256, emit="bytes") is launches[164]
    assert grids == [limit or 188 for limit in limits]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_limit_active_sm_count_prepares_kernels_for_green_ctx_partition() -> None:
    """Kernels prepared under limit_active_sm_count(compute_sms) fit a real Green Context partition."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.moe._shared.kernels.micro.kernel import MoEMicroKernelBackend
    from b12x.moe.fused_moe import _impl as fused_impl

    device = torch.device("cuda", 0)
    full_sms = get_num_sm(device)
    if full_sms < 64:
        pytest.skip(f"requires >= 64 SMs to split a Green Context, got {full_sms}")

    # Carve one minimal partition for the codec and execute compute on the remaining partition.
    streams, resources = split_device_green_ctx_by_sm_count(device, [full_sms - 16])
    compute_stream = streams[0]
    compute_sms = int(resources[0].sm.smCount)
    assert 8 <= compute_sms < full_sms

    m, k, n, num_experts, topk = 1, 5120, 1024, 16, 8
    with limit_active_sm_count(compute_sms, device=device):
        compiled_micro, capped_grid_x = fused_impl._get_micro_kernel(
            num_experts,
            m,
            k,
            n,
            topk,
            topk_ids_dtype=torch.int32,
            fast_math=False,
            share_input_across_experts=True,
            share_expert_scales=True,
            single_token=True,
            activation="silu",
            device=device,
            quant_mode="nvfp4",
            reserve_sms=0,
        )
    assert capped_grid_x <= compute_sms

    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    w1_fp4 = torch.zeros((num_experts, 2 * n, k // 2), dtype=torch.uint8, device=device)
    w1_bs = torch.full(
        (num_experts, 2 * n, k // 16), 0x38, dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.zeros((num_experts, k, n // 2), dtype=torch.uint8, device=device)
    w2_bs = torch.full(
        (num_experts, k, n // 16), 0x38, dtype=torch.uint8, device=device
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    topk_ids = torch.arange(topk, dtype=torch.int32, device=device).view(m, topk)
    topk_weights = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=device)
    inter = torch.empty((m * topk * n,), dtype=torch.uint32, device=device)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    b_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
    b_ep = torch.zeros((1,), dtype=torch.int32, device=device)

    with torch.cuda.stream(compute_stream):
        assert device_utils.get_max_active_clusters(1, device=device) == compute_sms
        with track_capture_min_compute_sms() as tracker:
            MoEMicroKernelBackend.launch(
                compiled_micro,
                x=x,
                w1_fp4=w1_fp4,
                w1_blockscale=w1_bs,
                w1_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                inter_fp32=inter,
                w2_fp4=w2_fp4,
                w2_blockscale=w2_bs,
                w2_alphas=ones,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                out=out,
                barrier_count=b_cnt,
                barrier_epoch=b_ep,
                m=m,
                grid_x=capped_grid_x,
            )
    compute_stream.synchronize()
    assert 0 < tracker["min_compute_sms"] <= compute_sms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_limit_active_sm_count_preparation_session_compile_pool_dsmem(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """PreparationSession(compile_workers=1) + DSMEM TC-GEMV stay consistent under limit_active_sm_count."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import _a16
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from b12x.preparation import PreparationSession, PreparedCall, require_prepared

    device = torch.device("cuda", 0)
    full_sms = get_num_sm(device)
    if full_sms < 64:
        pytest.skip(f"requires >= 64 SMs to split a Green Context, got {full_sms}")

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "compile"))

    streams, resources = split_device_green_ctx_by_sm_count(device, [full_sms - 16])
    compute_stream = streams[0]
    compute_sms = int(resources[0].sm.smCount)
    assert 8 <= compute_sms <= full_sms - 8

    # Boundary block count fits a single split_k=4 cluster wave at full_sms
    # ((full_sms // 4) * 2) while exceeding compute_sms ((compute_sms // 4) * 2).
    boundary_blocks = (compute_sms // 4) * 2 + 2
    assert boundary_blocks <= (full_sms // 4) * 2

    m, k = 8, 5120
    gen = torch.Generator(device="cpu").manual_seed(20261219)
    x = (torch.randn((m, k), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    cfg = BlockscaledConfig(
        mode="a16",
        a16_backend="tc_gemv",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
    )

    for n_blocks, expect_uncapped_dsmem, expect_capped_dsmem in (
        (16, True, True),
        (boundary_blocks, True, False),
    ):
        n = n_blocks * 16
        mx_vals = (torch.randn((n, k), generator=gen) * 1.25).to(
            device=device, dtype=torch.float8_e4m3fn
        )
        mx_exp = torch.randint(
            123, 129, (n, k // 32), generator=gen, dtype=torch.uint8
        ).to(device)
        w_mx = blockscaled.pack_weight(mx_vals, mx_exp)
        w_ref = (
            mx_vals.float()
            * torch.exp2(mx_exp.float() - 127.0).repeat_interleave(32, dim=1)
        ).to(torch.bfloat16)
        out_uncapped = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        out_capped = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        q_mx = blockscaled.query_from_call(
            x, w_mx, out=out_capped, activation_mode="a16"
        )
        pv, ps, gs, _ = _a16._weight_parts(w_mx)

        # First prepare uncapped in-process to verify zero memory-cache ProgramKey collision.
        plan_uncapped = blockscaled.plan(q_mx, override=cfg)
        with PreparationSession(
            device=device,
            autotune=True,
            compile_workers=1,
            cache_dir=tmp_path / f"tuning_uncapped_{n_blocks}",
        ) as uncapped_session:
            uncapped_session.prepare(
                (
                    plan_uncapped.request(
                        name=f"uncapped_{n_blocks}",
                        prepare_call=lambda st,
                        _pv=pv,
                        _ps=ps,
                        _gs=gs,
                        _out=out_uncapped: PreparedCall(
                            run=lambda: st.run(x, _pv, _ps, _gs, out=_out),
                            output=_out,
                        ),
                    ),
                )
            )
            st_uncapped = require_prepared(
                plan_uncapped, plan_uncapped.component_id, device
            )
            assert (
                getattr(st_uncapped.programs["gemm"], "use_dsmem", None)
                is expect_uncapped_dsmem
            )

        # Prepare under limit_active_sm_count(compute_sms) via CompilePool (n_blocks=16)
        # and compile_in_process (boundary_blocks), then verify frozen serving on the
        # live Green Context after exiting limit_active_sm_count.
        plan_capped = blockscaled.plan(q_mx, override=cfg)
        with limit_active_sm_count(compute_sms, device=device):
            capped_session = PreparationSession(
                device=device,
                autotune=True,
                compile_workers=1 if n_blocks == 16 else 0,
                cache_dir=tmp_path / f"tuning_capped_{n_blocks}",
            )
        try:
            with limit_active_sm_count(compute_sms, device=device):
                capped_session.prepare(
                    (
                        plan_capped.request(
                            name=f"capped_{n_blocks}",
                            prepare_call=lambda st,
                            _pv=pv,
                            _ps=ps,
                            _gs=gs,
                            _out=out_capped: PreparedCall(
                                run=lambda: st.run(x, _pv, _ps, _gs, out=_out),
                                output=_out,
                            ),
                        ),
                    )
                )
                st_capped = require_prepared(
                    plan_capped, plan_capped.component_id, device
                )
                assert (
                    getattr(st_capped.programs["gemm"], "use_dsmem", None)
                    is expect_capped_dsmem
                )

            # Serve on the live Green Context stream after exiting limit_active_sm_count
            # while the session is frozen.
            capped_session.freeze()
            with torch.cuda.stream(compute_stream):
                blockscaled.mm(x, w_mx, out=out_capped, plan=plan_capped)
            compute_stream.synchronize()
        finally:
            capped_session.close()

        ref = (x.float() @ w_ref.float().T).to(torch.bfloat16)
        torch.testing.assert_close(out_capped, ref, rtol=2e-2, atol=2e-2)
