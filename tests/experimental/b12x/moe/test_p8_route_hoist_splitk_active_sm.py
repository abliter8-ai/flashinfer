"""CPU and CUDA contract tests for P8 route-hoist SM-relative split-K, prologue grids, and active-SM sizing."""

from __future__ import annotations

import ast
import contextlib
import inspect
import textwrap
import types

import cutlass
import pytest
import torch

from b12x._lib.utils import device as device_utils
from b12x.moe._shared.p8 import p8_native_kernel
from b12x.moe._shared.p8.kernels import route_hoist_dynamic as rhd
from b12x.moe._shared.p8.kernels import route_hoist_k5 as rhk5
from b12x.moe._shared.p8.scratch import p8_launch_layout
from tests.experimental.b12x.conftest import require_b12x


def _reference_188_split_k(base_tasks: int, input_k128_tiles: int) -> int:
    if base_tasks <= 64 and (input_k128_tiles % 10) == 0:
        return 10
    if base_tasks <= 64 and (input_k128_tiles & 3) == 0:
        return 8
    if base_tasks <= 144 and (input_k128_tiles % 5) == 0:
        return 5
    if base_tasks <= 640 and (input_k128_tiles & 3) == 0:
        return 4
    if base_tasks <= 1024 and (input_k128_tiles & 3) == 0:
        return 2
    return 1


def _bind_cpu_route_hoist_k5(
    monkeypatch: pytest.MonkeyPatch,
    *,
    p8_grouped_rp2: bool = True,
    rp2_stride: int = 192,
    num_topk: int = 8,
    num_warps: int = 4,
    p8_pipeline_stages: int = 2,
    split_k_enabled: bool = True,
):
    monkeypatch.setattr(rhk5, "Int32", int)
    monkeypatch.setattr(rhk5, "Int64", int)
    monkeypatch.setattr(cutlass, "const_expr", lambda x: x)

    if split_k_enabled:
        kernel = rhk5.P8H128FC1KernelRP2(full_coupled=True, per_expert_rates=True)
    else:
        kernel = rhk5.P8H128FC1Kernel(full_coupled=True, per_expert_rates=True)
    kernel.p8_grouped_rp2 = p8_grouped_rp2
    kernel.p8_input_rowpack_stride = rp2_stride
    kernel.num_topk = num_topk
    kernel.num_warps = num_warps
    kernel.p8_pipeline_stages = p8_pipeline_stages
    kernel._split_k_partials_base = types.MethodType(
        rhk5.P8H128NarrowFC1Kernel._split_k_partials_base.__wrapped__, kernel
    )
    kernel._choose_split_k = types.MethodType(
        rhk5.P8H128NarrowFC1Kernel._choose_split_k.__wrapped__, kernel
    )
    return kernel


def test_choose_split_k_preserves_exact_188sm_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At sm_budget >= 188 (and when omitted), _choose_split_k is bit-exact across warp/stage configs."""
    huge_scale = 1 << 30
    for num_warps, stages in ((4, 2), (8, 2), (4, 3), (8, 3)):
        kernel = _bind_cpu_route_hoist_k5(
            monkeypatch, num_warps=num_warps, p8_pipeline_stages=stages
        )
        for k128 in (40, 32, 30, 25, 22):
            for base_tasks in range(1, 1100):
                expected = _reference_188_split_k(base_tasks, k128)
                assert (
                    kernel._choose_split_k(8, base_tasks, k128, huge_scale) == expected
                ), (num_warps, stages, k128, base_tasks, "default")
                for sm_budget in (188, 192, 256):
                    got = kernel._choose_split_k(
                        8, base_tasks, k128, huge_scale, sm_budget
                    )
                    assert got == expected, (
                        num_warps,
                        stages,
                        k128,
                        base_tasks,
                        sm_budget,
                    )


def test_choose_split_k_single_wave_bounds_residency_and_no_148_187_cliff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify residency-matched wave_ctas, monotonicity across 1..256 SMs, and no 4->1 cliff on 148..187 SMs."""
    huge_scale = 1 << 30

    # Verify _grouped_rp2_wave_ctas_per_sm matches actual grouped RP2 residency.
    for num_warps, stages, grouped_rp2, expected_ctas in (
        (4, 2, True, 4),
        (8, 2, True, 2),
        (4, 3, True, 2),
        (8, 3, True, 2),
        (4, 2, False, 4),
        (8, 3, False, 4),
    ):
        kernel = _bind_cpu_route_hoist_k5(
            monkeypatch,
            num_warps=num_warps,
            p8_pipeline_stages=stages,
            p8_grouped_rp2=grouped_rp2,
        )
        assert kernel._grouped_rp2_wave_ctas_per_sm() == expected_ctas

    for num_warps, stages in ((4, 2), (8, 2), (4, 3), (8, 3)):
        kernel = _bind_cpu_route_hoist_k5(
            monkeypatch,
            num_warps=num_warps,
            p8_pipeline_stages=stages,
            p8_grouped_rp2=True,
        )
        ctas_per_sm = 4 if (num_warps == 4 and stages == 2) else 2

        for k128 in (40, 32, 30, 25, 22):
            # Full 1..256 SM sweep checking invariants and no 4 -> 1 cliff for base_tasks in [145, 640].
            for sm_budget in range(1, 257):
                wave_ctas = sm_budget * ctas_per_sm
                single_wave_cap = min(wave_ctas, 144)

                # Inside the small-task single-wave regime (bt <= min(wave_ctas, 144)),
                # split_k must be non-increasing in bt and keep bt * split_k <= wave_ctas.
                prev_split = 10
                for bt in range(1, single_wave_cap + 1):
                    got = kernel._choose_split_k(8, bt, k128, huge_scale, sm_budget)
                    assert got in (1, 2, 4, 5, 8, 10)
                    assert got <= _reference_188_split_k(bt, k128)
                    if sm_budget < 188:
                        assert bt * got <= wave_ctas, (
                            f"overflowed wave: w={num_warps}, s={stages}, k128={k128}, "
                            f"sm={sm_budget}, bt={bt}, sk={got}"
                        )
                        assert got <= prev_split, (
                            f"non-monotonic in bt: w={num_warps}, s={stages}, "
                            f"k128={k128}, sm={sm_budget}, bt={bt}"
                        )
                    prev_split = got

                # Outside single_wave_cap (including all base_tasks in [145, 640] on 148..187 SMs),
                # multi-wave split-K must match the exact 4/2/1 tail-smoothing rungs (no 4->1 cliff).
                for bt in (
                    single_wave_cap + 1,
                    145,
                    192,
                    216,
                    432,
                    640,
                    641,
                    864,
                    1024,
                    1025,
                ):
                    if bt <= single_wave_cap or sm_budget >= 188:
                        continue
                    got = kernel._choose_split_k(8, bt, k128, huge_scale, sm_budget)
                    if (k128 & 3) == 0:
                        expected_mw = 4 if bt <= 640 else (2 if bt <= 1024 else 1)
                    else:
                        expected_mw = 1
                    assert got == expected_mw, (
                        num_warps,
                        stages,
                        k128,
                        sm_budget,
                        bt,
                        got,
                        expected_mw,
                    )

            # Across increasing SM budgets in 1..256 while inside single_wave_cap,
            # split_k must be monotonically non-decreasing in sm_budget.
            for bt in (1, 8, 16, 24, 32, 48, 54, 64, 96, 108, 128, 144):
                prev_sm_split = 1
                for sm_budget in range(1, 257):
                    if sm_budget < 188 and bt > min(sm_budget * ctas_per_sm, 144):
                        continue
                    got = kernel._choose_split_k(8, bt, k128, huge_scale, sm_budget)
                    assert got >= prev_sm_split, (
                        f"non-monotonic in sm_budget: w={num_warps}, s={stages}, "
                        f"k128={k128}, bt={bt}, sm={sm_budget}"
                    )
                    prev_sm_split = got

        # Non-positive sm_budget clamps to 1 SM cleanly.
        for bad_sm in (0, -1, -48):
            for bt in (1, 2, 4, 32):
                assert kernel._choose_split_k(
                    8, bt, 40, huge_scale, bad_sm
                ) == kernel._choose_split_k(8, bt, 40, huge_scale, 1)


def test_choose_split_k_gb10_48sm_and_reserved_sm_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check 48-SM GB10 (fc1_warps=4 and fc1_warps=8) plus 148/170/180-SM reserved-SM preservation."""
    huge_scale = 1 << 30

    # 1. 48-SM GB10 with fc1_warps=4, stages=2 (4 CTAs/SM -> wave_ctas=192, single_wave_cap=144).
    k_w4 = _bind_cpu_route_hoist_k5(
        monkeypatch, num_warps=4, p8_pipeline_stages=2, p8_grouped_rp2=True
    )
    # DSv4.1 TP2 (k128=40, K=6, I=1152 -> 9 tiles).
    assert k_w4._choose_split_k(6, 54, 40, huge_scale, 48) == 2
    assert k_w4._choose_split_k(12, 108, 40, huge_scale, 48) == 1
    assert k_w4._choose_split_k(24, 216, 40, huge_scale, 48) == 4
    assert k_w4._choose_split_k(48, 432, 40, huge_scale, 48) == 4
    assert k_w4._choose_split_k(96, 864, 40, huge_scale, 48) == 2
    # GLM-5.3 Flash (k128=32, K=8, I=512/1024).
    assert k_w4._choose_split_k(8, 32, 32, huge_scale, 48) == 4
    assert k_w4._choose_split_k(16, 64, 32, huge_scale, 48) == 2
    assert k_w4._choose_split_k(32, 128, 32, huge_scale, 48) == 1
    assert k_w4._choose_split_k(64, 256, 32, huge_scale, 48) == 4
    assert k_w4._choose_split_k(64, 512, 32, huge_scale, 48) == 4
    assert k_w4._choose_split_k(128, 1024, 32, huge_scale, 48) == 2
    # Tiny decode shapes still reach split_k=10/8/5.
    assert k_w4._choose_split_k(4, 16, 40, huge_scale, 48) == 10
    assert k_w4._choose_split_k(4, 16, 32, huge_scale, 48) == 8
    assert k_w4._choose_split_k(4, 24, 32, huge_scale, 48) == 8
    assert k_w4._choose_split_k(4, 36, 40, huge_scale, 48) == 5

    # 2. 48-SM GB10 with SM121 default fc1_warps=8 (2 CTAs/SM -> wave_ctas=96, single_wave_cap=96).
    for num_warps, stages in ((8, 2), (4, 3), (8, 3)):
        k_w8 = _bind_cpu_route_hoist_k5(
            monkeypatch,
            num_warps=num_warps,
            p8_pipeline_stages=stages,
            p8_grouped_rp2=True,
        )
        # Single-wave shapes (bt <= 96): keep bt * sk <= 96.
        assert k_w8._choose_split_k(4, 8, 40, huge_scale, 48) == 10
        assert k_w8._choose_split_k(4, 12, 32, huge_scale, 48) == 8
        assert k_w8._choose_split_k(4, 16, 40, huge_scale, 48) == 5
        assert k_w8._choose_split_k(4, 24, 32, huge_scale, 48) == 4
        assert k_w8._choose_split_k(8, 32, 32, huge_scale, 48) == 2
        assert k_w8._choose_split_k(6, 54, 40, huge_scale, 48) == 1
        assert k_w8._choose_split_k(16, 64, 32, huge_scale, 48) == 1
        # Multi-wave shapes (bt > 96): preserve multi-wave split_k=4/2 smoothing.
        assert k_w8._choose_split_k(12, 108, 40, huge_scale, 48) == 4
        assert k_w8._choose_split_k(32, 128, 32, huge_scale, 48) == 4
        assert k_w8._choose_split_k(24, 216, 40, huge_scale, 48) == 4
        assert k_w8._choose_split_k(48, 432, 40, huge_scale, 48) == 4
        assert k_w8._choose_split_k(96, 864, 40, huge_scale, 48) == 2

    # 3. 148-SM SM103, 170-SM SM120, and 180-SM (188 with reserve_sms=8) keep split_k=4 on [145, 640].
    for sm in (148, 170, 180, 187):
        for bt in (145, 192, 256, 432, 640):
            assert k_w4._choose_split_k(32, bt, 40, huge_scale, sm) == 4
            assert k_w4._choose_split_k(32, bt, 32, huge_scale, sm) == 4
        # At 180 SMs (reserve_sms=8 on 188-SM GPU), wave_ctas=720 preserves 188-SM across all bt!
        if sm == 180:
            for k128 in (40, 32):
                for bt in (1, 32, 64, 108, 144, 145, 432, 640, 864, 1024, 1025):
                    assert k_w4._choose_split_k(
                        8, bt, k128, huge_scale, 180
                    ) == _reference_188_split_k(bt, k128)


def test_split_k_scratch_capacity_bounds_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allocated P8 scratch always covers selected split-K partials, falling back to 1 when tight."""
    for experts, hidden, intermediate, topk in (
        (384, 5120, 1152, 6),
        (288, 4096, 512, 8),
        (288, 4096, 1024, 8),
        (4, 4096, 512, 8),
    ):
        for num_warps, stages in ((4, 2), (8, 2)):
            kernel = _bind_cpu_route_hoist_k5(
                monkeypatch,
                num_topk=topk,
                rp2_stride=192,
                num_warps=num_warps,
                p8_pipeline_stages=stages,
            )
            k128 = hidden // 128
            inter_tiles = intermediate // 128
            for tokens in (1, 2, 4, 8, 16):
                layout = p8_launch_layout(
                    tokens=tokens,
                    tile_m=16,
                    direct=True,
                    intermediate=intermediate,
                    hidden=hidden,
                    experts=experts,
                    topk=topk,
                    grouped_scales=False,
                    rp2_stride=192,
                )
                num_routes = tokens * topk
                base_tasks = num_routes * inter_tiles
                allocated_scale_bytes = (experts + 1 + num_routes) * 16 * (k128 * 16)
                assert layout.region("scale_flat").nbytes >= allocated_scale_bytes

                partials_base = kernel._split_k_partials_base(num_routes, k128)
                for sm_budget in (16, 40, 44, 48, 84, 128, 148, 170, 188):
                    split_k = kernel._choose_split_k(
                        num_routes, base_tasks, k128, allocated_scale_bytes, sm_budget
                    )
                    if split_k > 1:
                        need_bytes = partials_base + base_tasks * split_k * 1024
                        assert need_bytes <= allocated_scale_bytes
                        assert need_bytes <= layout.region("scale_flat").nbytes

                # Tight scratch (1 byte short of required partials) must fall back to split_k=1.
                sk_48 = kernel._choose_split_k(
                    num_routes, base_tasks, k128, allocated_scale_bytes, 48
                )
                if sk_48 > 1:
                    need_bytes = partials_base + base_tasks * sk_48 * 1024
                    assert (
                        kernel._choose_split_k(
                            num_routes, base_tasks, k128, need_bytes - 1, 48
                        )
                        == 1
                    )


def test_route_hoist_k5_call_threads_sm_budget_to_kernel_and_grid_z(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host __call__ threads sm_budget and matches wave_ctas_per_sm grid caps across warp/stage configs."""

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]):
            self.shape = shape

    monkeypatch.setattr(rhk5.cute, "recast_tensor", lambda t, _dtype: t)

    for split_k_enabled, num_warps, stages in (
        (True, 4, 2),
        (True, 8, 2),
        (True, 4, 3),
        (False, 4, 2),
    ):
        kernel = _bind_cpu_route_hoist_k5(
            monkeypatch,
            p8_grouped_rp2=True,
            num_warps=num_warps,
            p8_pipeline_stages=stages,
            split_k_enabled=split_k_enabled,
        )
        recorded: list[tuple[tuple, dict]] = []

        class _Launcher:
            def __init__(self, args: tuple):
                self._args = args

            def launch(self, **kwargs):
                recorded.append((self._args, kwargs))

        kernel.kernel = lambda *args: _Launcher(args)
        dummy = _FakeTensor((1,))
        alpha = _FakeTensor((384,))
        # M=2, topk=6 -> 12 routes, inter_tiles=9 -> base_tasks=108, k128=40.
        task_expert = _FakeTensor((12,))
        ctas_per_sm = kernel._grouped_rp2_wave_ctas_per_sm()

        for sm_budget in (0, 48, 188):
            recorded.clear()
            rhk5.P8H128NarrowFC1Kernel.__call__.__wrapped__(
                kernel,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                task_expert,
                dummy,
                dummy,
                alpha,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                40,
                9,
                9,
                sm_budget,
                object(),
            )
            assert len(recorded) == 1
            k_args, launch_kw = recorded[0]
            expected_sm = max(1, sm_budget)
            # Final argument to kernel(...) is sm_budget so device matches host.
            assert k_args[-1] == expected_sm
            if split_k_enabled:
                if expected_sm == 188:
                    expected_split = 5
                elif expected_sm == 48 and ctas_per_sm == 4:
                    expected_split = 1
                else:
                    expected_split = 4
                expected_grid_z = min(108 * expected_split, expected_sm * ctas_per_sm)
                assert launch_kw["grid"] == (1, 1, expected_grid_z)
            else:
                assert launch_kw["grid"] == (1, 1, expected_sm * kernel.cta_budget)

    # Verify kernel() device body forwards sm_budget into _choose_split_k.
    kernel_src = textwrap.dedent(
        inspect.getsource(rhk5.P8H128NarrowFC1Kernel.kernel.__wrapped__)
    )
    tree = ast.parse(kernel_src)
    fn_def = tree.body[0]
    assert isinstance(fn_def, ast.FunctionDef)
    assert fn_def.args.args[-1].arg == "sm_budget"
    split_k_calls = [
        node
        for node in ast.walk(fn_def)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_choose_split_k"
    ]
    assert len(split_k_calls) == 1
    assert len(split_k_calls[0].args) == 5
    assert isinstance(split_k_calls[0].args[4], ast.Name)
    assert split_k_calls[0].args[4].id == "sm_budget"


def test_grouped_m64_prologue_scales_input_and_route_grids_from_sm_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P8GroupedM64PrologueKernel caps input grid at 5*sm_budget and route grid at min(64, sm_budget)."""

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]):
            self.shape = shape

    monkeypatch.setattr(rhd, "Int32", int)
    monkeypatch.setattr(cutlass, "const_expr", lambda x: x)
    monkeypatch.setattr(rhd.cute, "recast_tensor", lambda t, _dtype: t)

    prologue = rhd.P8GroupedM64PrologueKernel()
    launches: dict[str, dict] = {}

    def _recorder(name: str):
        class _Launch:
            def launch(self, **kwargs):
                launches[name] = kwargs

        return lambda *_args: _Launch()

    prologue.kernel_input_and_zero = _recorder("input")
    prologue.kernel_hist = _recorder("hist")
    prologue.kernel_scan_scatter = _recorder("scatter")
    dummy = _FakeTensor((1,))

    for tokens, hidden, mac, skip_prep, exp_in_grid, exp_route_grid in (
        # Large prefill saturates 5 * sm_budget cap.
        (2048, 5120, None, None, 940, 64),
        (2048, 5120, 188, None, 940, 64),
        (2048, 5120, 170, None, 850, 64),
        (2048, 5120, 70, None, 350, 64),
        (2048, 5120, 48, None, 240, 48),
        (2048, 5120, 44, None, 220, 44),
        (2048, 5120, 40, None, 200, 40),
        (2048, 5120, 16, None, 80, 16),
        (2048, 5120, 1, None, 5, 1),
        (2048, 5120, 0, None, 5, 1),
        (2048, 5120, -8, None, 5, 1),
        # Small token count stays below cap.
        (64, 4096, 48, None, 64, 48),
        (64, 4096, 188, None, 64, 64),
        # skip_input_prep forces input grid_x=1 while preserving SM-clamped route_grid.
        (2048, 5120, 48, 1, 1, 48),
        (2048, 5120, 188, 1, 1, 64),
    ):
        launches.clear()
        rhd.P8GroupedM64PrologueKernel.__call__.__wrapped__(
            prologue,
            _FakeTensor((tokens, hidden)),
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            9,
            object(),
            skip_input_prep=skip_prep,
            max_active_clusters=mac,
        )
        assert launches["input"]["grid"] == (exp_in_grid, 1, 1)
        assert launches["hist"]["grid"] == (exp_route_grid, 1, 1)
        assert launches["scatter"]["grid"] == (exp_route_grid, 1, 1)

    # Verify chunk partitioning over dynamic gdimx covers [0, num_routes) disjointly.
    for gdimx in (1, 16, 40, 44, 48, 64):
        for num_routes in (0, 1, 7, 48, 64, 1000, 16384):
            chunk = (num_routes + gdimx - 1) // gdimx
            covered: list[int] = []
            for bid in range(gdimx):
                r_begin = bid * chunk
                r_end = min(r_begin + chunk, num_routes)
                if r_begin < r_end:
                    covered.extend(range(r_begin, r_end))
            assert covered == list(range(num_routes))


def test_dynamic_backend_m64_prefill_forwards_effective_mac_to_prologue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P8DynamicKernelBackend forwards effective_mac (after reserve_sms) to P8GroupedM64PrologueKernel."""

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]):
            self.shape = shape

    monkeypatch.setattr(rhd, "Int32", int)
    monkeypatch.setattr(cutlass, "const_expr", lambda x: x)

    backend = object.__new__(rhd.P8DynamicKernelBackend)
    backend.tile_shape_mnk = (64, 128, 128)
    backend._use_grouped_rp2_decode = lambda: False
    backend._use_grouped_m16_1plane = lambda: False
    backend._use_grouped_m64_prefill = lambda: True

    captured: dict[str, object] = {}

    def _fake_prologue(*_args, **kwargs):
        captured["prologue_mac"] = kwargs["max_active_clusters"]

    class _FakePhaseKernel:
        def __init__(self, name: str):
            self._name = name
            self.p8_use_pdl = False

        def __call__(self, *args):
            captured[f"{self._name}_mac"] = args[-2]

    backend.p8_grouped_m64_prologue_kernel = _fake_prologue
    backend.materialized_phase1_kernel = _FakePhaseKernel("phase1")
    backend.materialized_phase2_kernel = _FakePhaseKernel("phase2")

    dummy = _FakeTensor((512, 4096))
    w13 = _FakeTensor((1024, 4096))
    w2 = _FakeTensor((4096, 512))
    rhd.P8DynamicKernelBackend.__call__.__wrapped__(
        backend,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        w13,
        dummy,
        w2,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        48,
        object(),
        w13_rp=dummy,
        w13_sfb_rp=dummy,
        down_rp=dummy,
        down_sfb_rp=dummy,
        reserve_sms=4,
        trellis_rotations=dummy,
    )
    assert captured == {"prologue_mac": 44, "phase1_mac": 44, "phase2_mac": 44}


def test_p8_native_kernel_uses_effective_cooperative_sms_on_both_launch_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_routed_fc1_fc2 and forward delegate directly to effective_cooperative_sms -> get_active_sm_count."""
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.plan import P8ProgramSpec

    assert not hasattr(p8_native_kernel, "get_visible_sm_count")
    assert not hasattr(p8_native_kernel, "get_active_sm_count")

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(
            cls,
            shape: tuple[int, ...],
            *,
            dtype: torch.dtype = torch.bfloat16,
            device: torch.device = torch.device("cuda", 0),
        ):
            base = torch.empty(shape, dtype=dtype, device="meta")
            obj = torch.Tensor._make_subclass(cls, base, require_grad=False)
            obj._fake_device = device
            return obj

        @property
        def device(self) -> torch.device:
            return self._fake_device

        def data_ptr(self) -> int:
            return 4096

        def narrow(self, dim: int, start: int, length: int) -> _FakeCudaTensor:
            shape = list(self.shape)
            shape[dim] = length
            return _FakeCudaTensor(
                tuple(shape), dtype=self.dtype, device=self._fake_device
            )

        def view(self, *args):
            if len(args) == 1 and isinstance(args[0], torch.dtype):
                elem_ratio = (
                    self.element_size() / torch.empty((), dtype=args[0]).element_size()
                )
                shape = list(self.shape)
                shape[-1] = int(round(shape[-1] * elem_ratio))
                return _FakeCudaTensor(
                    tuple(shape), dtype=args[0], device=self._fake_device
                )
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
            return _FakeCudaTensor(shape, dtype=self.dtype, device=self._fake_device)

        def reshape(self, *shape) -> _FakeCudaTensor:
            if len(shape) == 1 and isinstance(shape[0], tuple):
                shape = shape[0]
            if shape == (-1,):
                return _FakeCudaTensor(
                    (self.numel(),), dtype=self.dtype, device=self._fake_device
                )
            return _FakeCudaTensor(shape, dtype=self.dtype, device=self._fake_device)

    dev = torch.device("cuda", 0)
    monkeypatch.setattr(p8_native_kernel, "_gptr", lambda *_a, **_kw: 0)
    monkeypatch.setattr(p8_native_kernel, "current_cuda_stream", lambda: object())

    active_sm_calls: list[tuple[object, object]] = []
    real_get_active = device_utils.get_active_sm_count

    def _spy_get_active(device=None, **kwargs):
        active_sm_calls.append((device, kwargs.get("available_sms")))
        return real_get_active(device, **kwargs)

    monkeypatch.setattr(device_utils, "get_active_sm_count", _spy_get_active)

    checked_macs: list[int] = []
    compiled_macs: list[int] = []

    def _fake_require_min(_compiled, *, max_active_clusters: int, **_kw):
        checked_macs.append(max_active_clusters)

    def _fake_compiled(*args, **_kwargs):
        compiled_macs.append(args[-8])

    monkeypatch.setattr(
        p8_native_kernel, "require_dynamic_min_compute_sms", _fake_require_min
    )

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
    )
    spec = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "p25", "k3", "k4"),
        experts=288,
        hidden=4096,
        intermediate=512,
        topk=8,
    )

    def _make_runtime():
        rt = object.__new__(p8_native_kernel.P8NativeTPMoE)
        rt.device = dev
        rt.program_spec = spec
        rt.experts = 288
        rt.hidden = 4096
        rt.intermediate = 512
        rt.topk = 8
        rt.full_coupled = True
        rt.deterministic_output = True
        rt.compact_input_storage = True
        rt.scale_component = None
        rt.p8_down_remainder = False
        rt.p8_dx2_rowpack = True
        rt.p8_input_rowpack = True
        rt.fc1_broadcast_a = True
        rt.rp2_skip_input_clear = True
        rt.debug_capture = False
        rt.mac_override = None
        rt.grid_policy = True
        rt.prefill_chunk_tokens = 0
        rt.expert_rate = _FakeCudaTensor((288,), dtype=torch.int32, device=dev)
        rt.w13_expert_base_upload = _FakeCudaTensor(
            (288,), dtype=torch.int64, device=dev
        )
        rt.w2_expert_base = _FakeCudaTensor((288,), dtype=torch.int64, device=dev)
        rt.w13_dummy = 0
        rt.w2_dummy = 0
        rt.sentinel = _FakeCudaTensor((1,), dtype=torch.uint8, device=dev)
        rt.w13_scale_mx = _FakeCudaTensor((1,), dtype=torch.uint8, device=dev)
        rt.w2_scale_mx = _FakeCudaTensor((1,), dtype=torch.uint8, device=dev)
        rt.w13_stream = _FakeCudaTensor((1,), dtype=torch.int32, device=dev)
        rt.w13_sfb = _FakeCudaTensor((1,), dtype=torch.int32, device=dev)
        rt.w2_stream = _FakeCudaTensor((1,), dtype=torch.int32, device=dev)
        rt.w2_sfb = _FakeCudaTensor((1,), dtype=torch.int32, device=dev)
        rt.ones = _FakeCudaTensor((1,), dtype=torch.float32, device=dev)
        rt.zero_lut = _FakeCudaTensor((1,), dtype=torch.uint8, device=dev)
        rt.scale_component_packed = _FakeCudaTensor(
            (1,), dtype=torch.float16, device=dev
        )

        def _fake_compile(_spec, materialized, *, small_m, expected_m):
            tile_m = 16 if small_m else (64 if expected_m > 256 else 32)
            return p8_native_kernel._CompiledArm(
                compiled=_fake_compiled,
                tile_m=tile_m,
                materialized=materialized,
                mac=64,
                fp16_route_output=True,
                uses_cooperative_frontend=False,
                external_materialized_fc1=True,
            )

        rt._compile = _fake_compile
        rt._workspace = lambda _scratch, layout: _FakeCudaTensor(
            (layout.nbytes,), dtype=torch.uint8, device=dev
        )
        rt._check_output = lambda out, _m: out
        return rt

    rt = _make_runtime()
    # Test both direct RP2 decode (m=4, tile_m=16) and non-cooperative M64 prefill (m=512, tile_m=64).
    for m in (4, 512):
        x = _FakeCudaTensor((m, 4096), dtype=torch.bfloat16, device=dev)
        topk_ids = _FakeCudaTensor((m, 8), dtype=torch.int32, device=dev)
        topk_weights = _FakeCudaTensor((m, 8), dtype=torch.float32, device=dev)
        out = _FakeCudaTensor((m, 4096), dtype=torch.bfloat16, device=dev)
        scratch = _FakeCudaTensor((1024,), dtype=torch.uint8, device=dev)

        for phys_sms, green_sms, sm_limit, reserve_sms, expected_mac in (
            (188, None, None, 0, 188),
            (48, None, None, 0, 48),
            (48, None, None, 4, 44),
            (48, None, 24, 0, 24),
            (48, None, 24, 4, 20),
            (188, 16, None, 0, 16),
            (188, 16, 12, 2, 10),
        ):
            monkeypatch.setattr(device_utils, "get_num_sm", lambda _d, n=phys_sms: n)
            monkeypatch.setattr(
                device_utils,
                "_active_green_ctx_sm_count",
                lambda _ord, stream=None, g=green_sms: g,
            )

            ctx = (
                device_utils.limit_active_sm_count(sm_limit, device=0)
                if sm_limit is not None
                else contextlib.nullcontext()
            )
            with ctx:
                # 1. Exercise run_routed_fc1_fc2
                active_sm_calls.clear()
                checked_macs.clear()
                compiled_macs.clear()
                rt.run_routed_fc1_fc2(
                    topk_weights,
                    topk_ids,
                    scratch=scratch,
                    x=x,
                    prepacked_input=False,
                    reserve_sms=reserve_sms,
                )
                assert active_sm_calls == [(dev, None)]
                assert checked_macs == [expected_mac]
                assert compiled_macs == [expected_mac]

                # 2. Exercise forward (__call__)
                active_sm_calls.clear()
                checked_macs.clear()
                compiled_macs.clear()
                rt(
                    x,
                    topk_weights,
                    topk_ids,
                    out=out,
                    scratch=scratch,
                    reserve_sms=reserve_sms,
                )
                assert active_sm_calls == [(dev, None)]
                assert checked_macs == [expected_mac]
                assert compiled_macs == [expected_mac]


def test_p8_route_hoist_splitk_and_m64_prologue_cuda_parity_and_graph() -> None:
    """CUDA parity for SM-relative split-K decode (fc1_warps=4 and 8) and M64 prefill across active SM budgets."""
    require_b12x()
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("requires SM120/SM121 Blackwell GPU")

    from b12x.moe._shared.p8.launch import P8LaunchConfig
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
        _synthetic_per_expert_v2_dense_sidecar,
    )

    dev = torch.device("cuda", 0)
    experts, hidden, intermediate, topk = 64, 5120, 1152, 6
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )

    # Compile direct RP2 decode (fc1_warps=4 and fc1_warps=8), unsplit reference (direct_tile_m=32),
    # and grouped M64 prefill (M=512..1024).
    rt.install_compiled_programs(compile_p8_programs(rt.program_spec, 16, 0), 16)
    cfg_w8 = P8LaunchConfig(fc1_warps=8)
    rt.install_compiled_programs(
        compile_p8_programs(rt.launch_spec(cfg_w8), 16, 0), 16, cfg_w8
    )
    cfg_unsplit = P8LaunchConfig(direct_tile_m=32)
    unsplit_spec = rt.launch_spec(cfg_unsplit)
    rt.install_compiled_programs(
        compile_p8_programs(unsplit_spec, 16, 0), 16, cfg_unsplit
    )
    rt.install_compiled_programs(compile_p8_programs(rt.program_spec, 1024, 0), 1024)

    (spec_dec,) = rt.scratch_specs(dev, 16)
    (spec_ref,) = rt.scratch_specs(dev, 16, cfg_unsplit)
    (spec_pre,) = rt.scratch_specs(dev, 1024)
    scratch_dec = torch.full((spec_dec.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
    scratch_ref = torch.full((spec_ref.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
    scratch_pre = torch.full((spec_pre.nbytes,), 0x5A, dtype=torch.uint8, device=dev)

    # 1. Direct RP2 decode across M in {1, 2, 4, 8, 16} (bt = 54, 108, 216, 432, 864)
    # for both fc1_warps=4 (4 CTAs/SM) and fc1_warps=8 (2 CTAs/SM).
    for m in (1, 2, 4, 8, 16):
        torch.manual_seed(300 + m)
        x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = (
            torch.arange(m * topk, device=dev, dtype=torch.int32).reshape(m, topk)
            % experts
        )
        w = torch.softmax(torch.randn(m, topk, device=dev, dtype=torch.float32), dim=-1)

        out_ref = torch.full_like(x, float("nan"))
        rt(x, w, ids, out=out_ref, scratch=scratch_ref, config=cfg_unsplit)
        torch.cuda.synchronize()
        assert torch.isfinite(out_ref).all()
        rms = float(out_ref.float().pow(2).mean().sqrt().item())
        assert rms > 0.05

        for cfg in (None, cfg_w8):
            out_full = torch.full_like(x, float("nan"))
            rt(x, w, ids, out=out_full, scratch=scratch_dec, config=cfg)

            out_lim = torch.full_like(x, float("nan"))
            with device_utils.limit_active_sm_count(24, device=0):
                rt(x, w, ids, out=out_lim, scratch=scratch_dec, config=cfg)

            out_graph = torch.full_like(x, float("nan"))
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    rt(x, w, ids, out=out_graph, scratch=scratch_dec, config=cfg)
                out_graph.fill_(float("nan"))
                scratch_dec.fill_(0x5A)
                graph.replay()
                torch.cuda.synchronize()
            finally:
                graph.reset()

            assert torch.isfinite(out_full).all()
            assert torch.isfinite(out_lim).all()
            assert torch.isfinite(out_graph).all()
            assert (
                float((out_full.float() - out_ref.float()).abs().max().item()) / rms
                <= 0.05
            )
            assert (
                float((out_lim.float() - out_ref.float()).abs().max().item()) / rms
                <= 0.05
            )
            assert torch.equal(out_graph, out_full)

    # 2. Grouped M64 prefill across M in {512, 1024} (exercising SM-scaled input_grid and route_grid):
    # verify full-SM eager, limit_active_sm_count(24), Green Context (16 SMs), and CUDAGraph parity.
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    green_streams, _green_resources = split_device_green_ctx_by_sm_count(dev, [16])
    for m in (512, 1024):
        torch.manual_seed(600 + m)
        x = torch.randn(m, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, experts, (m, topk), device=dev, dtype=torch.int32)
        w = torch.softmax(torch.randn(m, topk, device=dev, dtype=torch.float32), dim=-1)

        out_full = torch.full_like(x, float("nan"))
        rt(x, w, ids, out=out_full, scratch=scratch_pre)

        out_lim = torch.full_like(x, float("nan"))
        with device_utils.limit_active_sm_count(24, device=0):
            rt(x, w, ids, out=out_lim, scratch=scratch_pre)

        out_green = torch.full_like(x, float("nan"))
        torch.cuda.synchronize()
        with torch.cuda.stream(green_streams[0]):
            rt(x, w, ids, out=out_green, scratch=scratch_pre)
        torch.cuda.synchronize()

        out_graph = torch.full_like(x, float("nan"))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                rt(x, w, ids, out=out_graph, scratch=scratch_pre)
            out_graph.fill_(float("nan"))
            scratch_pre.fill_(0x5A)
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()

        assert torch.isfinite(out_full).all()
        assert torch.isfinite(out_lim).all()
        assert torch.isfinite(out_green).all()
        assert torch.isfinite(out_graph).all()
        rms = float(out_full.float().pow(2).mean().sqrt().item())
        assert rms > 0.05
        assert torch.equal(out_lim, out_full)
        assert torch.equal(out_green, out_full)
        assert torch.equal(out_graph, out_full)
