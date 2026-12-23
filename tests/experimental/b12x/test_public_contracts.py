"""Unit tests for the five public b12x contracts and compiler/memory/grid fixes."""

from __future__ import annotations

import importlib
import inspect
import threading
import types
import weakref

import pytest
import torch


def test_contextual_and_finalist_tuning_retired():
    import b12x.preparation as prep

    for removed in (
        "ContextCandidate",
        "ContextRaceResult",
        "Finalist",
        "FinalistPolicy",
        "FinalistRecord",
    ):
        assert not hasattr(prep, removed)
    assert not hasattr(prep.PreparationSession, "race_contexts")
    assert not hasattr(prep.Plan, "same_declaration_except_override")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("b12x.preparation.context")


def test_discovery_compiler_context_tracks_inprocess_libdevice_switch(
    monkeypatch, tmp_path
):
    from triton import knobs
    from b12x.preparation import _discovery

    lib_a = tmp_path / "libdevice-a.bc"
    lib_b = tmp_path / "libdevice-b.bc"
    lib_a.write_bytes(b"libdevice-a")
    lib_b.write_bytes(b"libdevice-b")

    original_knob = getattr(knobs.nvidia, "libdevice_path", None)
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    try:
        knobs.nvidia.libdevice_path = None
        before = _discovery._compiler_context((12, 0))
        knobs.nvidia.libdevice_path = str(lib_a)
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", str(lib_a))
        after_a = _discovery._compiler_context((12, 0))
        knobs.nvidia.libdevice_path = str(lib_b)
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", str(lib_b))
        after_b = _discovery._compiler_context((12, 0))
        assert before != after_a
        assert after_a != after_b
    finally:
        knobs.nvidia.libdevice_path = original_knob


def test_compile_plan_jit_compile_dispatch_is_thread_safe():
    from b12x._lib import compile_plan

    calls: list[tuple[str, int]] = []
    calls_lock = threading.Lock()
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    class FakeJit:
        def __init__(self):
            self.fn = lambda: None

        def compile(self, src, target=None, options=None):
            with calls_lock:
                calls.append(("real", threading.get_ident()))
            return ("compiled", src)

    jit = FakeJit()
    compile_plan._ensure_jit_compile_dispatch(jit)
    dispatch_fn = jit.compile
    assert getattr(dispatch_fn, "__b12x_compile_dispatch__", False)

    def worker(mode: str):
        try:
            barrier.wait()
            for _ in range(50):
                assert jit.compile is dispatch_fn
                if mode == "plan":
                    with compile_plan.plan_compilations():
                        with pytest.raises(TypeError, match="Triton AST"):
                            # _plan_triton expects an ASTSource; reaching it proves dispatch!
                            jit.compile(object())
                elif mode == "forbid":
                    with compile_plan.forbid_lowering():
                        with pytest.raises(TypeError, match="Triton AST"):
                            jit.compile(object())
                elif mode == "serial":
                    with compile_plan.serialized_compilations():
                        with pytest.raises(TypeError, match="Triton AST"):
                            jit.compile(object())
                else:
                    assert jit.compile("n") == ("compiled", "n")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(mode,))
        for mode in ("plan", "forbid", "serial", "normal")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(calls) == 50


def test_clear_tp_moe_caches_releases_w13_normalized_storages():
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _impl

    w1 = torch.zeros((2, 8, 16), dtype=torch.uint8)
    s1 = torch.zeros((2, 8, 1), dtype=torch.uint8)
    reg_key = (w1.data_ptr(), s1.data_ptr())
    _impl._W13_NORMALIZED_STORAGES[reg_key] = (w1, s1)
    assert fused_moe.is_w13_normalized(w1, s1)

    ref_w1 = weakref.ref(w1)
    del w1, s1
    # Before clearing caches, the dict held a strong reference.
    assert ref_w1() is not None

    fused_moe.clear_caches()
    assert reg_key not in _impl._W13_NORMALIZED_STORAGES
    assert ref_w1() is None


def test_island_wide_row_reductions_enforce_blocks_ge_rows():
    from b12x.comm import pcie
    from b12x.comm.pcie._island_v4_wide import (
        _validate_wide_grid,
        get_island_mix7168_wide_launcher,
        get_island_norm3584_wide_launcher,
        get_island_resnorm7168_wide_launcher,
    )

    _validate_wide_grid(rows=33, blocks=64, active_blocks=8)
    _validate_wide_grid(rows=64, blocks=64, active_blocks=16)

    with pytest.raises(ValueError, match="blocks >= rows"):
        _validate_wide_grid(rows=40, blocks=32, active_blocks=8)
    with pytest.raises(ValueError, match="blocks <= 64"):
        _validate_wide_grid(rows=40, blocks=96, active_blocks=8)
    with pytest.raises(ValueError, match="1 <= rows <= 64"):
        _validate_wide_grid(rows=65, blocks=64, active_blocks=8)
    with pytest.raises(ValueError, match="active_blocks <= blocks"):
        _validate_wide_grid(rows=16, blocks=16, active_blocks=24)

    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_norm3584_wide_launcher(0, 48, 0, blocks=32)
    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_resnorm7168_wide_launcher(0, 48, 0, blocks=32)
    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_mix7168_wide_launcher(0, 48, 1, 0, 0, False, False, 0, blocks=32)

    owner_32 = types.SimpleNamespace(blocks=32)
    owner_64 = types.SimpleNamespace(blocks=64)
    assert pcie.supports_island_fused_rows(owner_32, 32)
    assert not pcie.supports_island_fused_rows(owner_32, 33)
    assert pcie.supports_island_fused_rows(owner_64, 64)
    assert not pcie.supports_island_fused_rows(owner_64, 65)
    assert not pcie.supports_island_fused_rows(owner_32, 25, mix_active_blocks=8)
    assert pcie.supports_island_fused_rows(owner_32, 24, mix_active_blocks=8)


def test_pcie_allreduce_and_dcp_accept_explicit_kwargs():
    from b12x.comm.pcie.pcie_allreduce import PCIeAllReduce
    from b12x.comm.pcie.pcie_dcp_a2a import PCIeDCPA2A, PCIeDCPA2APool
    from b12x.comm.pcie.pcie_hierarchical import PCIeHierarchicalAllReduce

    for method in (PCIeAllReduce.from_exchange_group, PCIeAllReduce.from_process_group):
        params = inspect.signature(method).parameters
        assert {
            "algorithm_override",
            "hierarchical_deferred_consumption",
            "hierarchical_threads",
        } <= params.keys()

    hier_params = inspect.signature(PCIeHierarchicalAllReduce.__init__).parameters
    assert {"threads", "deferred_consumption"} <= hier_params.keys()

    for fn in (
        PCIeDCPA2A.__init__,
        PCIeDCPA2A.from_exchange_group,
        PCIeDCPA2A.from_process_group,
        PCIeDCPA2APool.__init__,
        PCIeDCPA2APool.from_exchange_group,
        PCIeDCPA2APool.from_process_group,
    ):
        params = inspect.signature(fn).parameters
        assert {"threads", "block_limit"} <= params.keys()


_TEST_WORKER_INIT_EVENTS: list[str] = []


def _record_test_worker_init() -> None:
    _TEST_WORKER_INIT_EVENTS.append("ran")


def test_worker_initializer_hook_and_preparation_public_api(tmp_path):
    from b12x.preparation import (
        PreparationSession,
        register_worker_initializer,
        unregister_worker_initializer,
        worker_initializers,
    )
    from b12x.preparation._cache import SelectionCache

    ref = register_worker_initializer(_record_test_worker_init)
    try:
        assert ref in worker_initializers()
        # Idempotent registration
        assert register_worker_initializer(_record_test_worker_init) == ref
        assert worker_initializers().count(ref) == 1
    finally:
        unregister_worker_initializer(_record_test_worker_init)
    assert ref not in worker_initializers()

    cache = SelectionCache(
        tmp_path,
        {
            "schema_version": 23,
            "tuning_cache_version": 1,
        },
    )
    cache.set_agreed_records({"k": {"assignment": {"x": 1}}})
    assert cache.get("k")["assignment"]["x"] == 1

    with PreparationSession(device=torch.device("cpu")) as session:
        session.check_thread()
        session.synchronize()
        assert not session.is_cancelled()
        assert session.scratch_limit is None
        session.cancel_tuning()
        assert session.is_cancelled()


def test_public_capability_flags_replace_source_sniffing():
    from b12x.gemm import blockscaled, wo_projection
    from b12x.comm import roce
    from b12x.sequence import gdn_decode

    assert wo_projection.SUPPORTS_QUANTIZE_C_MULTIROW is True
    assert blockscaled.SUPPORTS_DENSE_RESIDUAL_EPILOGUE is True
    assert blockscaled.SUPPORTS_DENSE_ROPE_EPILOGUE is True
    assert blockscaled.SUPPORTS_K_ALIGNMENT_64 is True
    assert blockscaled.SUPPORTS_SWIGLU_QUANTIZE_ROWS is True
    assert blockscaled.SUPPORTS_SWIGLU_QUANT_MTAIL_127 is True
    assert isinstance(roce.PROXY_ABI_VERSION, int) and roce.PROXY_ABI_VERSION >= 1
    assert callable(gdn_decode.plan_kda_fused_verify)


def test_plan_kda_fused_verify_registers_as_preparation_plan():
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs
    from b12x.sequence import gdn_decode

    recurrence_query = types.SimpleNamespace(
        recover_speculative_state=True,
        value_heads=4,
        key_heads=4,
        state_index_columns=4,
    )
    conv_query = types.SimpleNamespace(
        mode="decode",
        max_speculative_tokens=3,
        kernel_size=4,
        dilation=1,
        channels=3 * 4 * 128,
        round_before_silu=True,
    )
    recurrence_plan = types.SimpleNamespace(
        query=recurrence_query,
        contract=types.SimpleNamespace(
            encode_query=lambda q: {"value_heads": q.value_heads}
        ),
    )
    conv_plan = types.SimpleNamespace(
        query=conv_query,
        contract=types.SimpleNamespace(encode_query=lambda q: {"channels": q.channels}),
    )
    plan = gdn_decode.plan_kda_fused_verify(
        recurrence_plan,
        conv_plan,
        conv_weight=torch.empty((3 * 4 * 128, 4), dtype=torch.bfloat16),
        norm_weight=torch.empty((128,), dtype=torch.bfloat16),
        conv_state=torch.empty((8, 3 * 4 * 128, 3), dtype=torch.bfloat16),
    )
    assert isinstance(plan, Plan)
    jobs = plan_compile_jobs(plan, {}, None)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == CompileJob.DEVICE_ORDINAL


def test_paged_kv_write_check_layout_signature():
    from b12x.attention import paged_kv_write

    tensor = torch.empty((4, 16), dtype=torch.bfloat16)
    paged_kv_write.check_layout(
        "sample", tensor, device=torch.device("cpu"), rank=2, align=16
    )
    with pytest.raises(ValueError, match="rank 3"):
        paged_kv_write.check_layout(
            "sample", tensor, device=torch.device("cpu"), rank=3, align=16
        )


def test_public_boundary_exports_fused_moe():
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _binding_ops

    assert fused_moe.scale_templates is _binding_ops.scale_templates
    assert fused_moe.resolve_scale_buffers is _binding_ops._resolve_scale_buffers
    assert fused_moe.release_weight_views is _binding_ops.release_weight_views
    assert callable(fused_moe.plan_uses_split_materialized_dynamic)


def test_plan_uses_split_materialized_dynamic_public_facade(monkeypatch):
    """plan_uses_split_materialized_dynamic accepts Plan, _CompositePlan, TPMoEScratchPlan, and (launch_plan, caps)."""
    from types import MappingProxyType, SimpleNamespace

    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import (
        _impl,
        _preparation,
        _token_outer,
        api as fused_moe_api,
        trellismx_p8,
    )
    from b12x.preparation.types import (
        FrozenMapping,
        MemoryRequirements,
        Plan,
        Selection,
        _CompositePlan,
        _Prepared,
    )

    from b12x.moe.fused_moe._tuning import TUNING

    def _make_scratch_plan(flag: bool, max_tokens: int = 16):
        lp = SimpleNamespace(implementation="dynamic", _flag=flag)
        caps = SimpleNamespace(max_tokens=max_tokens)
        return _impl.TPMoEScratchPlan(
            caps=caps,
            layout=SimpleNamespace(),
            launch_plan=lp,
            _core_workspace_plan=SimpleNamespace(full_rotation=False),
            _scratch_specs=(),
        )

    monkeypatch.setattr(
        _preparation,
        "_plan_uses_split_materialized_dynamic",
        lambda lp, _caps: bool(getattr(lp, "_flag", False)),
    )
    monkeypatch.setattr(
        fused_moe_api,
        "_plan_uses_split_materialized_dynamic",
        lambda lp, _caps: bool(getattr(lp, "_flag", False)),
    )

    # 1. TPMoEScratchPlan (single-arg public scratch plan) and (launch_plan, caps)
    sp_true = _make_scratch_plan(True, max_tokens=16)
    sp_false = _make_scratch_plan(False, max_tokens=8)
    assert fused_moe.plan_uses_split_materialized_dynamic(sp_true) is True
    assert fused_moe.plan_uses_split_materialized_dynamic(sp_false) is False
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            sp_true.launch_plan, sp_true.caps
        )
        is True
    )
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            sp_false.launch_plan, sp_false.caps
        )
        is False
    )

    def _make_plan(state):
        p = Plan(
            contract=TUNING,
            query=SimpleNamespace(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=lambda _c, _d: MemoryRequirements(),
            _materialize=lambda _s, _d: state,
        )
        if state is not None:
            object.__setattr__(
                p,
                "_prepared",
                _Prepared(
                    state=state,
                    selection=Selection(
                        component_id="moe.decode",
                        query=FrozenMapping(),
                        config=SimpleNamespace(),
                        source="default",
                    ),
                    programs=frozenset(),
                    retained=None,
                    owners=(),
                    closers=(),
                    device=SimpleNamespace(ordinal=0, identity=None),
                ),
            )
        return p

    # 2. Unprepared Plan fails loudly.
    unprepared = _make_plan(None)
    with pytest.raises(RuntimeError, match="require a prepared MoE plan"):
        fused_moe.plan_uses_split_materialized_dynamic(unprepared, num_tokens=16)

    # 3. Prepared single-variant Plan (_FusedMoeState).
    state_true = _preparation._FusedMoeState(
        experts=SimpleNamespace(),
        scratch=sp_true,
        config=SimpleNamespace(),
        route_query=None,
        launchers=(),
        route_launcher=None,
    )
    state_false = _preparation._FusedMoeState(
        experts=SimpleNamespace(),
        scratch=sp_false,
        config=SimpleNamespace(),
        route_query=None,
        launchers=(),
        route_launcher=None,
    )
    plan_true = _make_plan(state_true)
    plan_false = _make_plan(state_false)
    assert fused_moe.plan_uses_split_materialized_dynamic(plan_true) is True
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(plan_true, num_tokens=16) is True
    )
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(plan_false, num_tokens=8)
        is False
    )
    with pytest.raises(ValueError, match="exceeds prepared MoE capacity"):
        fused_moe.plan_uses_split_materialized_dynamic(plan_true, num_tokens=17)

    # 4. Prepared multi-capacity _CompositePlan (_FusedMoeCapacityState).
    comp = _CompositePlan(
        component_id="moe.decode",
        capacity_metadata=FrozenMapping(),
        variants={8: plan_false, 16: plan_true},
        _assemble=lambda _states, _dev: None,
    )
    object.__setattr__(
        comp,
        "_prepared",
        _Prepared(
            state=_preparation._FusedMoeCapacityState(
                MappingProxyType({8: state_false, 16: state_true})
            ),
            selection=Selection(
                component_id="moe.decode",
                query=FrozenMapping(),
                config=SimpleNamespace(),
                source="default",
            ),
            programs=frozenset(),
            retained=None,
            owners=(),
            closers=(),
            device=SimpleNamespace(ordinal=0, identity=None),
        ),
    )
    with pytest.raises(ValueError, match="num_tokens is required"):
        fused_moe.plan_uses_split_materialized_dynamic(comp)
    assert fused_moe.plan_uses_split_materialized_dynamic(comp, num_tokens=8) is False
    assert fused_moe.plan_uses_split_materialized_dynamic(comp, num_tokens=16) is True

    # 5. Non-dynamic states (_TrellisMxP8State and _TokenOuterState) return False.
    p8_state = trellismx_p8._TrellisMxP8State(
        experts=SimpleNamespace(),
        max_tokens=16,
        config=SimpleNamespace(),
        scratch=SimpleNamespace(),
    )
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            _make_plan(p8_state), num_tokens=8
        )
        is False
    )
    tok_state = object.__new__(_token_outer.State)
    object.__setattr__(tok_state, "query", SimpleNamespace(tokens=16))
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            _make_plan(tok_state), num_tokens=8
        )
        is False
    )

    # 6. Unsupported input raises TypeError.
    with pytest.raises(TypeError, match="expects a prepared Plan"):
        fused_moe.plan_uses_split_materialized_dynamic(object())


def test_decode_public_contracts_and_preparation():
    import b12x
    import b12x.moe
    from b12x import decode
    from b12x.decode._preparation import _build_layout
    from b12x.decode._trellismx_layer import (
        TrellisMXPostFfnKernel,
        TrellisMXPreFfnKernel,
    )
    from b12x.decode._tuning import DecodeLayerQuery
    from b12x.decode._w4a8_layer import W4A8DecodeLayerKernel
    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        get_compiled_w4a8_weight_pack,
        tag_compiled_w4a8_weight_pack,
    )
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs
    from b12x.preparation.catalog import get_tuning_contract

    assert "decode" not in b12x._GROUPS
    assert b12x.moe.decode is decode
    assert b12x.find_op("moe.decode") is decode.META
    assert decode.SUPPORTS_PERSISTENT_W4A8_DECODE is True
    assert decode.SUPPORTS_PERSISTENT_TRELLISMX_P8_DECODE is True
    assert decode.SUPPORTS_TP3_RANK2_ZERO_PAD_SKIP is True
    assert decode.GB202_SMALL_M_SMEM_LIMIT <= 33_109
    assert decode.GB202_MID_M_SMEM_LIMIT <= 50_176

    contract = get_tuning_contract("moe.decode")
    assert contract is decode.TUNING

    # Verify both TP4 (I_local=576, n64_tail) and TP3 (I_local=768, G=3) W4A8 + P8 plans!
    for world_size, inter_local, local_groups, backend in (
        (4, 576, 2, "w4a8"),
        (3, 768, 3, "w4a8"),
        (4, 576, 2, "trellismx_p8"),
        (3, 768, 3, "trellismx_p8"),
    ):
        plan = decode.plan_decode_layer(
            backend=backend,
            world_size=world_size,
            rank=world_size - 1,
            hidden_size=5120,
            inter_local=inter_local,
            experts=384,
            top_k=6,
            local_groups=local_groups,
            rank_dim=1024,
            group_width=4096,
            max_tokens=16,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
        assert isinstance(plan, Plan)
        cfg = plan.contract.default_config(plan.query, None)
        jobs = plan_compile_jobs(plan, cfg, None)
        assert len(jobs) >= 1
        assert all(isinstance(j, CompileJob) for j in jobs)

    # Verify preparation layout matches kernel.scratch_layout() exactly across group_width/experts.
    for group_width in (4096, 5120):
        for has_attn_fn in (True, False):
            for max_tokens in (16, 64):
                q = DecodeLayerQuery(
                    backend="w4a8",
                    hidden_size=5120,
                    inter_local=576,
                    experts=128,
                    top_k=4,
                    local_groups=2,
                    rank_dim=1024,
                    group_width=group_width,
                    world_size=4,
                    max_tokens=max_tokens,
                    has_attn_fn=has_attn_fn,
                )
                k = W4A8DecodeLayerKernel(
                    hidden_size=q.hidden_size,
                    inter_local=q.inter_local,
                    experts=q.experts,
                    top_k=q.top_k,
                    local_groups=q.local_groups,
                    rank_dim=q.rank_dim,
                    group_width=q.group_width,
                    world_size=q.world_size,
                    max_tokens=q.max_tokens,
                    has_attn_fn=q.has_attn_fn,
                )
                assert _build_layout(q) == k.scratch_layout()

    for experts in (32, 128, 384):
        for max_tokens in (16, 64):
            q = DecodeLayerQuery(
                backend="trellismx_p8",
                hidden_size=5120,
                experts=experts,
                top_k=6,
                local_groups=2,
                rank_dim=1024,
                group_width=4096,
                world_size=4,
                max_tokens=max_tokens,
            )
            pre = TrellisMXPreFfnKernel(
                hidden_size=q.hidden_size,
                experts=q.experts,
                top_k=q.top_k,
                local_groups=q.local_groups,
                rank_dim=q.rank_dim,
                group_width=q.group_width,
                world_size=q.world_size,
                max_tokens=q.max_tokens,
            )
            post = TrellisMXPostFfnKernel(
                hidden_size=q.hidden_size,
                experts=q.experts,
                top_k=q.top_k,
                local_groups=q.local_groups,
                rank_dim=q.rank_dim,
                world_size=q.world_size,
                max_tokens=q.max_tokens,
            )
            assert _build_layout(q) == pre.scratch_layout() == post.scratch_layout()

    # Verify W4A8 weight-pack tagging helper contract.
    sentinel = types.SimpleNamespace()
    tag_compiled_w4a8_weight_pack(sentinel, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT)
    assert (
        get_compiled_w4a8_weight_pack(sentinel) == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )

    # Verify fail-closed validation on unsupported shared_inter % 64 != 0 shapes.
    from b12x.decode._ops import _resolve_channel_ipc_kwargs
    from b12x.decode._preparation import PreparedDecodeState
    from b12x.decode._tuning import DecodeLayerConfig, TUNING

    for bad_sh in (-64, 32, 96, 224, 288):
        bad_q = DecodeLayerQuery(
            backend="w4a8",
            hidden_size=5120,
            inter_local=576,
            experts=32,
            top_k=6,
            local_groups=2,
            rank_dim=1024,
            group_width=4096,
            shared_inter=bad_sh,
            world_size=1,
            max_tokens=16,
        )
        with pytest.raises(ValueError, match="shared_inter"):
            TUNING.validate_query(bad_q, None)
        with pytest.raises(ValueError, match="shared_inter"):
            W4A8DecodeLayerKernel(
                hidden_size=5120,
                inter_local=576,
                shared_inter=bad_sh,
                world_size=1,
                max_tokens=16,
            )
        with pytest.raises(ValueError, match="shared_inter"):
            TrellisMXPreFfnKernel(
                hidden_size=5120,
                shared_inter=bad_sh,
                world_size=1,
                max_tokens=16,
            )
        with pytest.raises(ValueError, match="shared_inter"):
            TrellisMXPostFfnKernel(
                hidden_size=5120,
                shared_inter=bad_sh,
                world_size=1,
                max_tokens=16,
            )

    # Verify Plan.invocation isolates num_banks & slot_bias, and TUNING validates transport/use_pdl.
    p_b1 = decode.plan_decode_layer(
        backend="w4a8", world_size=2, rank=0, max_tokens=16, num_banks=1
    )
    p_b2 = decode.plan_decode_layer(
        backend="w4a8", world_size=2, rank=0, max_tokens=16, num_banks=2
    )
    assert p_b1.invocation != p_b2.invocation
    assert p_b1.invocation["num_banks"] == 1
    assert p_b2.invocation["num_banks"] == 2

    q_tp2 = DecodeLayerQuery(backend="w4a8", world_size=2, rank=0, max_tokens=16)
    for bad_t in ("bypass", "auto"):
        with pytest.raises(ValueError, match="transport"):
            TUNING.validate_config(
                q_tp2, DecodeLayerConfig(transport=bad_t, use_pdl=True), None
            )
    cfg_no_pdl = DecodeLayerConfig(transport="oneshot", use_pdl=False)
    TUNING.validate_config(q_tp2, cfg_no_pdl, None)
    p_no_pdl = decode.plan_decode_layer(q_tp2, override=cfg_no_pdl)
    assert p_no_pdl.override == cfg_no_pdl

    # Verify _resolve_channel_ipc_kwargs rejects compiled num_banks mismatch against 2-bank channel.
    fake_chan = types.SimpleNamespace(
        device=torch.device("cpu"),
        world_size=2,
        rank=0,
        _peer_table_ptrs=types.SimpleNamespace(data_ptr=lambda: 0x1000),
        _signal_table_ptrs=types.SimpleNamespace(data_ptr=lambda: 0x2000),
        _device_slot_selection=True,
        _graph_slot_bias=0,
        _eager_slot=0,
        shard_bytes=16 * 5120 * 2 * 4,
        region_bytes=16 * 5120 * 2 * 4 * 2,
    )
    # Build a minimal channel object accepted by decode_channel_sentinel_params via monkeypatch-free stub:
    from b12x.decode import _ops as decode_ops

    orig_peek = decode_ops._peek_sentinel_params
    try:
        decode_ops._peek_sentinel_params = lambda _ch, **_kw: (
            0x1000,
            0x2000,
            16 * 5120 // 8 * 4,
            16 * 5120 // 8 * 8,
            False,
            0,
        )
        bad_state = PreparedDecodeState(
            query=q_tp2,
            config=DecodeLayerConfig(transport="oneshot", use_pdl=True),
            layout=_build_layout(q_tp2),
            runner=types.SimpleNamespace(kernel=types.SimpleNamespace(num_banks=1)),
            post_runner=None,
        )
        with pytest.raises(ValueError, match="num_banks"):
            _resolve_channel_ipc_kwargs(bad_state, fake_chan, dual_ar=True)
        # Conflicting caller IPC override must fail closed instead of silently overriding via setdefault.
        with pytest.raises(ValueError, match="conflicting with validated channel"):
            decode_ops._merge_validated_ipc_kwargs(
                {"bank_stride_packs": 0},
                {"bank_stride_packs": 4096, "slot_mode": 2},
                label="run_w4a8_decode_layer",
            )
    finally:
        decode_ops._peek_sentinel_params = orig_peek

    # DecodeLayerConfig.transport is required (no invalid multi-GPU "bypass" default).
    with pytest.raises(TypeError):
        DecodeLayerConfig(use_pdl=False)  # type: ignore[call-arg]

    # Eager PCIe state.eager_slot must NOT advance when launch validation fails or m == 0.
    import b12x.comm.pcie.pcie_oneshot as pcie_oneshot

    fake_ch_state = types.SimpleNamespace(
        eager_tables=(0x1000, 0x2000),
        eager_buffer_bytes=8 * 1024 * 1024,
        signal_table_address=0x3000,
        plain_payload_ready_region_packs=8 * 1024 * 1024 // 16,
        device_slot_selection=False,
        eager_slot=0,
        slot_bias=0,
    )
    fake_channel = types.SimpleNamespace(
        device=torch.device("cpu"),
        world_size=2,
        rank=0,
        _ptr=1,
        _ext=types.SimpleNamespace(_state=lambda _ptr: fake_ch_state),
    )
    orig_is_capturing = pcie_oneshot._is_current_stream_capturing
    try:
        pcie_oneshot._is_current_stream_capturing = lambda _dev: False

        # 1) Rejected bank mismatch does not mutate eager_slot.
        with pytest.raises(ValueError, match="num_banks"):
            _resolve_channel_ipc_kwargs(bad_state, fake_channel, dual_ar=True)
        assert fake_ch_state.eager_slot == 0

        # 2) Rejected conflicting caller IPC override or runner error does not mutate eager_slot.
        calls: list[dict[str, object]] = []

        def _fake_runner(**kw):
            calls.append(kw)
            if kw.get("fail_runner"):
                raise ValueError("runner rejected launch")

        class _CallableRunner:
            kernel = types.SimpleNamespace(num_banks=3, max_tokens=4)
            layout = types.SimpleNamespace(total_bytes=16)

            def __call__(self, **kw):
                return _fake_runner(**kw)

        good_state = PreparedDecodeState(
            query=q_tp2,
            config=DecodeLayerConfig(transport="oneshot", use_pdl=False),
            layout=_build_layout(q_tp2),
            runner=_CallableRunner(),
            post_runner=None,
        )
        fake_plan = decode.plan_decode_layer(q_tp2, override=cfg_no_pdl)
        object.__setattr__(
            fake_plan,
            "_prepared",
            types.SimpleNamespace(closed=False, state=good_state),
        )
        with pytest.raises(ValueError, match="conflicting with validated channel"):
            decode_ops.run_w4a8_decode_layer(
                fake_plan,
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((2, 4, 5120)),
                channel=fake_channel,
                bank_stride_packs=0,
            )
        assert fake_ch_state.eager_slot == 0

        with pytest.raises(ValueError, match="runner rejected launch"):
            decode_ops.run_w4a8_decode_layer(
                fake_plan,
                scratch=torch.empty(16, dtype=torch.uint8),
                channel=fake_channel,
                resid_in=torch.empty((2, 4, 5120)),
                fail_runner=True,
            )
        assert fake_ch_state.eager_slot == 0

        # 3) Zero-token early return (m == 0) does not mutate eager_slot.
        decode_ops.run_w4a8_decode_layer(
            fake_plan,
            scratch=torch.empty(16, dtype=torch.uint8),
            channel=fake_channel,
            resid_in=torch.empty((0, 4, 5120)),
        )
        assert fake_ch_state.eager_slot == 0

        # 4) Successful non-empty eager launch advances eager_slot exactly once (slot 0 then slot 1).
        decode_ops.run_w4a8_decode_layer(
            fake_plan,
            scratch=torch.empty(16, dtype=torch.uint8),
            channel=fake_channel,
            resid_in=torch.empty((2, 4, 5120)),
        )
        assert fake_ch_state.eager_slot == 1
        assert calls[-1]["peer_table_address"] == 0x1000
        decode_ops.run_w4a8_decode_layer(
            fake_plan,
            scratch=torch.empty(16, dtype=torch.uint8),
            channel=fake_channel,
            resid_in=torch.empty((2, 4, 5120)),
        )
        assert fake_ch_state.eager_slot == 2
        assert calls[-1]["peer_table_address"] == 0x2000

        # 5) TrellisMX 3-stage eager launch: rejected post_kwargs or rows>max_tokens leaves
        #    eager_slot untouched; valid launch uses slot 0 (pre) and slot 1 (post) and commits +2.
        fake_ch_state.eager_slot = 0
        q_tmx = DecodeLayerQuery(
            backend="trellismx_p8", world_size=2, rank=0, max_tokens=4
        )
        tmx_calls: list[tuple[str, dict[str, object]]] = []

        class _TmxPreRunner:
            kernel = types.SimpleNamespace(
                num_banks=3, max_tokens=4, p8_input_mode="1plane", rp2_stride=0
            )
            layout = types.SimpleNamespace(total_bytes=16)

            def __call__(self, **kw):
                tmx_calls.append(("pre", kw))
                return (torch.empty((2, 6)), torch.empty((2, 6), dtype=torch.int32))

        class _TmxPostRunner:
            kernel = types.SimpleNamespace(
                num_banks=3, max_tokens=4, fp16_route_output=False
            )
            layout = types.SimpleNamespace(total_bytes=16)

            def __call__(self, **kw):
                tmx_calls.append(("post", kw))

        p8_view_meta = {
            "supports_prepacked_input": True,
            "p8_input_mode": "1plane",
            "rp2_stride": 0,
            "fp16_route_output": False,
        }
        p8_stage2_calls: list[int] = []

        def _fake_scratch_views(m, sc, config=None):
            if m == 0:
                raise ValueError("select_arm does not accept zero rows")
            return {
                "gate_up_suh": None,
                "packed_a": None,
                "scale_flat": None,
                "down_svh": None,
                **p8_view_meta,
            }

        def _fake_run_routed(tw, ti, scratch=None, config=None, prepacked_input=True):
            p8_stage2_calls.append(int(tw.shape[0]))
            return (
                torch.empty((int(tw.shape[0]), 6, 5120), dtype=torch.float32),
                bool(p8_view_meta["fp16_route_output"]),
            )

        fake_p8_moe = types.SimpleNamespace(
            scratch_views=_fake_scratch_views,
            run_routed_fc1_fc2=_fake_run_routed,
        )
        tmx_state = PreparedDecodeState(
            query=q_tmx,
            config=DecodeLayerConfig(transport="oneshot", use_pdl=False),
            layout=_build_layout(q_tmx),
            runner=_TmxPreRunner(),
            post_runner=_TmxPostRunner(),
        )
        tmx_plan = decode.plan_decode_layer(q_tmx, override=cfg_no_pdl)
        object.__setattr__(
            tmx_plan, "_prepared", types.SimpleNamespace(closed=False, state=tmx_state)
        )
        with pytest.raises(ValueError, match="conflicting with validated channel"):
            decode_ops.run_trellismx_decode_layer(
                tmx_plan,
                p8_moe=fake_p8_moe,
                p8_scratch=torch.empty(16, dtype=torch.uint8),
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((2, 4, 5120)),
                resid_out=torch.empty((2, 4, 5120)),
                channel=fake_channel,
                pre_kwargs={},
                post_kwargs={"bank_stride_packs": 0},
            )
        assert fake_ch_state.eager_slot == 0
        with pytest.raises(ValueError, match="exceeds compiled max_tokens"):
            decode_ops.run_trellismx_decode_layer(
                tmx_plan,
                p8_moe=fake_p8_moe,
                p8_scratch=torch.empty(16, dtype=torch.uint8),
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((8, 4, 5120)),
                resid_out=torch.empty((8, 4, 5120)),
                channel=fake_channel,
                pre_kwargs={},
                post_kwargs={},
            )
        assert fake_ch_state.eager_slot == 0
        decode_ops.run_trellismx_decode_layer(
            tmx_plan,
            p8_moe=fake_p8_moe,
            p8_scratch=torch.empty(16, dtype=torch.uint8),
            scratch=torch.empty(16, dtype=torch.uint8),
            resid_in=torch.empty((2, 4, 5120)),
            resid_out=torch.empty((2, 4, 5120)),
            channel=fake_channel,
            pre_kwargs={},
            post_kwargs={},
        )
        assert fake_ch_state.eager_slot == 2
        assert tmx_calls[0][0] == "pre"
        assert tmx_calls[0][1]["peer_table_address"] == 0x1000
        assert tmx_calls[1][0] == "post"
        assert tmx_calls[1][1]["peer_table_address"] == 0x2000

        # 6) Empty TrellisMX batch (m == 0) is a clean no-op: never touches scratch_views,
        #    runners, or channel eager_slot.
        prev_calls = len(tmx_calls)
        prev_s2 = len(p8_stage2_calls)
        decode_ops.run_trellismx_decode_layer(
            tmx_plan,
            p8_moe=fake_p8_moe,
            p8_scratch=torch.empty(16, dtype=torch.uint8),
            scratch=torch.empty(16, dtype=torch.uint8),
            resid_in=torch.empty((0, 4, 5120)),
            resid_out=torch.empty((0, 4, 5120)),
            channel=fake_channel,
            pre_kwargs={},
            post_kwargs={},
        )
        assert fake_ch_state.eager_slot == 2
        assert len(tmx_calls) == prev_calls
        assert len(p8_stage2_calls) == prev_s2

        # 7) P8 metadata mismatches (fp16_route_output, p8_input_mode, rp2_stride,
        #    supports_prepacked_input) reject BEFORE Stage 1 launches or mutates eager_slot.
        for field, bad_val, match in (
            ("fp16_route_output", True, "fp16_route_output"),
            ("p8_input_mode", "rp2", "p8_input_mode"),
            ("rp2_stride", 192, "rp2_stride"),
            (
                "supports_prepacked_input",
                False,
                "supports_prepacked_input|prepacked_input",
            ),
        ):
            orig_val = p8_view_meta[field]
            try:
                p8_view_meta[field] = bad_val
                with pytest.raises(ValueError, match=match):
                    decode_ops.run_trellismx_decode_layer(
                        tmx_plan,
                        p8_moe=fake_p8_moe,
                        p8_scratch=torch.empty(16, dtype=torch.uint8),
                        scratch=torch.empty(16, dtype=torch.uint8),
                        resid_in=torch.empty((2, 4, 5120)),
                        resid_out=torch.empty((2, 4, 5120)),
                        channel=fake_channel,
                        pre_kwargs={},
                        post_kwargs={},
                    )
                assert fake_ch_state.eager_slot == 2
                assert len(tmx_calls) == prev_calls
            finally:
                p8_view_meta[field] = orig_val

        # 8) Multi-GPU IPC validation: missing channel without raw IPC, mismatched
        #    world_size/rank/device, and conflicting TrellisMX streams fail before launch.
        with pytest.raises(ValueError, match="raw IPC"):
            decode_ops.run_w4a8_decode_layer(
                fake_plan,
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((2, 4, 5120)),
                channel=None,
            )
        with pytest.raises(ValueError, match="raw IPC"):
            decode_ops.run_trellismx_decode_layer(
                tmx_plan,
                p8_moe=fake_p8_moe,
                p8_scratch=torch.empty(16, dtype=torch.uint8),
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((2, 4, 5120)),
                resid_out=torch.empty((2, 4, 5120)),
                channel=None,
                pre_kwargs={},
                post_kwargs={},
            )
        bad_ws_ch = types.SimpleNamespace(
            device=torch.device("cpu"),
            world_size=4,
            rank=0,
            _ptr=1,
            _ext=fake_channel._ext,
        )
        bad_rank_ch = types.SimpleNamespace(
            device=torch.device("cpu"),
            world_size=2,
            rank=1,
            _ptr=1,
            _ext=fake_channel._ext,
        )
        bad_dev_ch = types.SimpleNamespace(
            device=torch.device("cuda", 0),
            world_size=2,
            rank=0,
            _ptr=1,
            _ext=fake_channel._ext,
        )
        for bad_ch, pat in (
            (bad_ws_ch, "world_size"),
            (bad_rank_ch, "rank"),
            (bad_dev_ch, "device"),
        ):
            with pytest.raises(ValueError, match=pat):
                decode_ops.run_w4a8_decode_layer(
                    fake_plan,
                    scratch=torch.empty(16, dtype=torch.uint8),
                    resid_in=torch.empty((2, 4, 5120)),
                    channel=bad_ch,
                )
            with pytest.raises(ValueError, match=pat):
                decode_ops.run_trellismx_decode_layer(
                    tmx_plan,
                    p8_moe=fake_p8_moe,
                    p8_scratch=torch.empty(16, dtype=torch.uint8),
                    scratch=torch.empty(16, dtype=torch.uint8),
                    resid_in=torch.empty((2, 4, 5120)),
                    resid_out=torch.empty((2, 4, 5120)),
                    channel=bad_ch,
                    pre_kwargs={},
                    post_kwargs={},
                )
        with pytest.raises(ValueError, match="conflicting streams"):
            decode_ops.run_trellismx_decode_layer(
                tmx_plan,
                p8_moe=fake_p8_moe,
                p8_scratch=torch.empty(16, dtype=torch.uint8),
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((2, 4, 5120)),
                resid_out=torch.empty((2, 4, 5120)),
                channel=fake_channel,
                pre_kwargs={"stream": 101},
                post_kwargs={"stream": 202},
            )
        with pytest.raises(ValueError, match="only in pre_kwargs"):
            decode_ops.run_trellismx_decode_layer(
                tmx_plan,
                p8_moe=fake_p8_moe,
                p8_scratch=torch.empty(16, dtype=torch.uint8),
                scratch=torch.empty(16, dtype=torch.uint8),
                resid_in=torch.empty((2, 4, 5120)),
                resid_out=torch.empty((2, 4, 5120)),
                channel=fake_channel,
                pre_kwargs={"stream": 101},
                post_kwargs={},
            )
        assert fake_ch_state.eager_slot == 2
        assert len(tmx_calls) == prev_calls
        # Unified stream= propagates cleanly to both pre and post runners.
        decode_ops.run_trellismx_decode_layer(
            tmx_plan,
            p8_moe=fake_p8_moe,
            p8_scratch=torch.empty(16, dtype=torch.uint8),
            scratch=torch.empty(16, dtype=torch.uint8),
            resid_in=torch.empty((2, 4, 5120)),
            resid_out=torch.empty((2, 4, 5120)),
            channel=fake_channel,
            stream=303,
            pre_kwargs={},
            post_kwargs={},
        )
        assert tmx_calls[-2][1]["stream"] == 303
        assert tmx_calls[-1][1]["stream"] == 303
    finally:
        pcie_oneshot._is_current_stream_capturing = orig_is_capturing

    # api.is_supported validates shared_inter % 64 == 0 and backend-specific hidden_size alignment.
    orig_get_cap = torch.cuda.get_device_capability
    try:
        torch.cuda.get_device_capability = lambda _dev=None: (12, 0)
        assert decode.is_supported(torch.device("cuda", 0), shared_inter=0) is True
        assert decode.is_supported(torch.device("cuda", 0), shared_inter=32) is False
        assert decode.is_supported(torch.device("cuda", 0), shared_inter=64) is True
        assert decode.is_supported(torch.device("cuda", 0), shared_inter=96) is False
        assert (
            decode.is_supported(
                torch.device("cuda", 0), hidden_size=768, backend="w4a8"
            )
            is True
        )
        assert (
            decode.is_supported(
                torch.device("cuda", 0), hidden_size=768, backend="trellismx_p8"
            )
            is False
        )
        assert (
            decode.is_supported(
                torch.device("cuda", 0), hidden_size=1024, backend="trellismx_p8"
            )
            is True
        )
    finally:
        torch.cuda.get_device_capability = orig_get_cap

    # TileAllReduceKernel fails closed on bypass with world_size > 1, non-bypass with
    # world_size == 1, and non-warp-aligned / out-of-range thread counts.
    with pytest.raises(ValueError, match="transport='bypass'"):
        decode.TileAllReduceKernel(
            hidden_size=5120, world_size=2, rank=0, transport="bypass"
        )
    with pytest.raises(ValueError, match="world_size=1 requires transport='bypass'"):
        decode.TileAllReduceKernel(
            hidden_size=5120, world_size=1, rank=0, transport="oneshot"
        )
    for bad_threads in (0, 16, 48, 2048):
        with pytest.raises(ValueError, match="multiple of 32"):
            decode.TileAllReduceKernel(
                hidden_size=5120,
                world_size=1,
                rank=0,
                transport="bypass",
                threads=bad_threads,
            )

    # WO projection dimensions & RP2 plane-overlap checks fail closed in planning and direct compilation.
    for bad_kw, match in (
        ({"group_width": 576, "fuse_inv_rope": False, "max_tokens": 32}, "group_width"),
        ({"rank_dim": 96, "fuse_inv_rope": False, "max_tokens": 32}, "rank_dim"),
        ({"rank_dim": 192, "fuse_inv_rope": False, "max_tokens": 32}, "rank_dim"),
        (
            {"group_width": 640, "fuse_inv_rope": True, "max_tokens": 32},
            "fuse_inv_rope",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            decode.plan_decode_layer(backend="w4a8", world_size=1, rank=0, **bad_kw)
        with pytest.raises(ValueError, match=match):
            decode.W4A8DecodeLayerKernel(
                world_size=1, rank=0, transport="bypass", **bad_kw
            )
        with pytest.raises(ValueError, match=match):
            decode.TrellisMXPreFfnKernel(
                world_size=1, rank=0, transport="bypass", **bad_kw
            )
    assert (
        decode.is_supported(
            torch.device("cuda", 0), group_width=576, rank_dim=1024, backend="w4a8"
        )
        is False
        if torch.cuda.is_available()
        else True
    )
    # Valid non-256 multiple of 128 (group_width=640, fuse_inv_rope=False) is accepted.
    decode.W4A8DecodeLayerKernel(
        world_size=1,
        rank=0,
        transport="bypass",
        max_tokens=32,
        rank_dim=1024,
        group_width=640,
        fuse_inv_rope=False,
    )
    # RP2 overlapping stride rejected in both planning and direct TrellisMXPreFfnKernel.
    for bad_rp2 in (0, 8):
        with pytest.raises(ValueError, match="rp2_stride"):
            decode.plan_decode_layer(
                backend="trellismx_p8",
                world_size=1,
                rank=0,
                max_tokens=16,
                p8_input_mode="rp2",
                rp2_stride=bad_rp2,
            )
        with pytest.raises(ValueError, match="rp2_stride"):
            decode.TrellisMXPreFfnKernel(
                world_size=1,
                rank=0,
                transport="bypass",
                max_tokens=16,
                p8_input_mode="rp2",
                rp2_stride=bad_rp2,
            )

    # TrellisMX plan & scratch layout fail closed on hidden_size % 512 != 0.
    with pytest.raises(ValueError, match="512"):
        decode.plan_decode_layer(
            backend="trellismx_p8", world_size=1, rank=0, hidden_size=768
        )
    with pytest.raises(ValueError, match="512"):
        decode.compute_trellismx_decode_scratch_layout(
            max_tokens=16,
            hidden_size=768,
            local_groups=2,
            rank_dim=1024,
            experts=64,
            top_k=6,
        )

    # w4a8_ffn default transport uses kind="mlp" (1-shot up to M <= 8 at TP4),
    # whereas full-layer w4a8 uses kind="attn" (2-shot rsag at M=8 TP4).
    q_ffn_tp4 = DecodeLayerQuery(backend="w4a8_ffn", world_size=4, rank=0, max_tokens=8)
    q_full_tp4 = DecodeLayerQuery(backend="w4a8", world_size=4, rank=0, max_tokens=8)
    assert TUNING.configure(q_ffn_tp4, device=None).default.transport == "oneshot"
    assert TUNING.configure(q_full_tp4, device=None).default.transport == "rsag"
