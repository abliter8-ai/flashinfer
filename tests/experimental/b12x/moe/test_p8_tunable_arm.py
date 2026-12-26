"""CPU contract and CUDA parity/autotune tests for tunable TrellisMX P8 arm selection."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.moe._shared.p8.launch import (
    P8_ARM_MODES,
    P8_LAUNCH_AXES,
    P8_MAX_DIRECT_TOKENS,
    P8LaunchConfig,
    default_rp2_stride,
)
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.plan import (
    P8ProgramSpec,
    launch_spec,
    p8_capacity_launch_rows,
    p8_capacity_scratch_nbytes,
    select_arm,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    P8_BACKEND,
    P8_TUNING,
    TrellisMxP8Query,
)
from b12x.preparation import DeviceIdentity, FrozenMapping

_SM121_48 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM121_44 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=44,
    product_name="NVIDIA RTX Spark 44SM",
)
_SM121_40 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=40,
    product_name="NVIDIA RTX Spark 40SM",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)


def _make_query(**overrides) -> TrellisMxP8Query:
    defaults = dict(
        backend=P8_BACKEND,
        package="b12x",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=20,
        bits=3,
        rate_set=("k2", "p25", "k3", "k4"),
        direct_tokens=16,
        mac_pin=0,
        grouped_tile_pin=0,
        csf_inline_scales=True,
        alphabet="e2m1",
        autotune_effort="default",
    )
    defaults.update(overrides)
    return TrellisMxP8Query(**defaults)


def _make_spec(**option_overrides) -> P8ProgramSpec:
    options = P8RuntimeOptions(**option_overrides)
    return P8ProgramSpec.from_options(
        options,
        rate_set=("k2", "p25", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM12x GPU required")
    return torch.device("cuda")


def test_p8_launch_config_arm_validation_and_round_trip() -> None:
    """P8LaunchConfig accepts auto/direct/grouped, round-trips, and decodes legacy payloads."""
    assert "arm" in P8_LAUNCH_AXES
    assert "arm" in P8_TUNING.config_fields
    assert P8_TUNING.config_schema_version == 33
    assert P8_TUNING.candidate_contract_version == 3
    assert P8LaunchConfig.serving().arm == "auto"

    identities = set()
    for arm in P8_ARM_MODES:
        cfg = P8LaunchConfig(arm=arm)
        payload = cfg.to_dict()
        assert payload["arm"] == arm
        assert P8LaunchConfig.from_config(FrozenMapping(payload)) == cfg
        identities.add(cfg.compile_identity())
    assert len(identities) == len(P8_ARM_MODES)

    # Legacy serialized payload without "arm" defaults to "auto".
    legacy_payload = P8LaunchConfig.serving().to_dict()
    legacy_payload.pop("arm")
    assert P8LaunchConfig.from_config(FrozenMapping(legacy_payload)) == (
        P8LaunchConfig.serving()
    )

    with pytest.raises(ValueError, match="P8 arm must be one of"):
        P8LaunchConfig(arm="invalid")
    for bad in (0, 1, True, None):
        with pytest.raises(TypeError, match="P8 launch axis arm must be a string"):
            P8LaunchConfig(arm=bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="optional"):
        P8LaunchConfig.from_config(
            FrozenMapping({**P8LaunchConfig.serving().to_dict(), "extra": 1})
        )
    missing_mac = P8LaunchConfig.serving().to_dict()
    missing_mac.pop("mac")
    with pytest.raises(ValueError, match="optional"):
        P8LaunchConfig.from_config(FrozenMapping(missing_mac))


def test_plan_select_arm_and_capacity_declaration() -> None:
    """launch_spec and select_arm route auto/direct/grouped and size capacities accurately."""
    spec = _make_spec(rp2_direct_max_tokens=16)

    # arm="auto": rows <= 16 direct, rows > 16 grouped; capacity 24 declares both arms.
    auto_spec = launch_spec(spec, P8LaunchConfig(arm="auto"))
    assert select_arm(auto_spec, 16) == (True, True)
    assert select_arm(auto_spec, 17) == (True, False)
    assert select_arm(auto_spec, 24) == (True, False)
    assert len(p8_capacity_launch_rows(auto_spec, 24)) == 2

    # arm="direct": every row 1..32 routes to direct; capacity declares only the direct arm.
    direct_spec_24 = launch_spec(spec, P8LaunchConfig(arm="direct", rp2_stride=192))
    for rows in (1, 16, 17, 24):
        assert select_arm(direct_spec_24, rows) == (True, True)
    assert p8_capacity_launch_rows(direct_spec_24, 24) == (1,)

    direct_spec_32 = launch_spec(spec, P8LaunchConfig(arm="direct", rp2_stride=256))
    assert select_arm(direct_spec_32, 32) == (True, True)
    assert p8_capacity_scratch_nbytes(direct_spec_32, 32) > p8_capacity_scratch_nbytes(
        direct_spec_24, 24
    )

    # arm="grouped": even rows <= 16 route to grouped.
    grouped_spec = launch_spec(spec, P8LaunchConfig(arm="grouped"))
    for rows in (1, 8, 16):
        assert select_arm(grouped_spec, rows) == (True, False)
    for rows in p8_capacity_launch_rows(grouped_spec, 16):
        assert select_arm(grouped_spec, rows)[1] is False

    # Reject arm="direct" when small_m_scheduler is off, RP2 is off for rows > 1, or rows > 192.
    no_small_m = _make_spec(small_m_scheduler=False)
    with pytest.raises(ValueError, match="small_m_scheduler=True"):
        launch_spec(no_small_m, P8LaunchConfig(arm="direct"))

    no_rp2 = P8ProgramSpec.from_options(
        P8RuntimeOptions(down_remainder="none", small_m_scheduler=True),
        rate_set=("k4",),
        alphabet="e4m3",
        experts=64,
        hidden=4096,
        intermediate=512,
        topk=8,
    )
    no_rp2_direct = launch_spec(no_rp2, P8LaunchConfig(arm="direct"))
    assert select_arm(no_rp2_direct, 1) == (True, True)
    with pytest.raises(ValueError, match="p8_input_rowpack=True"):
        select_arm(no_rp2_direct, 2)

    with pytest.raises(ValueError, match=f"at most {P8_MAX_DIRECT_TOKENS}"):
        select_arm(direct_spec_32, P8_MAX_DIRECT_TOKENS + 1)

    # select_arm enforces non-overlapping rp2_stride for direct P8NativeTPMoE callers too.
    with pytest.raises(ValueError, match="RP2 carrier stride 192 must exceed the 192"):
        select_arm(direct_spec_24, 32)
    narrow_stride_spec = launch_spec(spec, P8LaunchConfig(arm="direct", rp2_stride=128))
    with pytest.raises(ValueError, match="RP2 carrier stride 128 must exceed the 774"):
        select_arm(narrow_stride_spec, 129)


def test_parameter_space_crossover_band_disjoint_union_and_stride_scaling() -> None:
    """Crossover band races grouped vs direct as a disjoint union with legal rp2_stride."""
    # DS4.1 (csf=True, e2m1, K=6) on 48-SM SM121: DEFAULT races 3 distinct
    # deduplicated mac values (0=48, 24, 36): direct band M=16 = 8*3=24,
    # crossover M=17..32 = 6+12=18, pure grouped M=33 = 6.
    q16 = _make_query(num_tokens=16)
    c16 = [cfg for _, cfg in P8_TUNING.choices(q16, _SM121_48)]
    assert {cfg.arm for cfg in c16} == {"auto"}
    assert {cfg.mac for cfg in c16} == {0, 24, 36}
    assert len(c16) == 24  # 2 stages x 2 warps x 2 strides (192,128) x 3 mac

    for tokens, expected_direct_stride in ((18, 192), (20, 192), (24, 192), (32, 256)):
        q = _make_query(num_tokens=tokens)
        choices = [cfg for _, cfg in P8_TUNING.choices(q, _SM121_48)]
        auto_cfgs = [cfg for cfg in choices if cfg.arm == "auto"]
        direct_cfgs = [cfg for cfg in choices if cfg.arm == "direct"]
        assert len(auto_cfgs) == 6
        assert len(direct_cfgs) == 12
        assert len(choices) == 18
        # Auto (grouped) arm pins direct axes to serving values and uses auto stride.
        assert all(
            cfg.direct_tile_m == 0
            and cfg.fc1_pipeline_stages == 2
            and cfg.fc1_warps == 4
            and cfg.rp2_stride == 192
            for cfg in auto_cfgs
        )
        assert {cfg.grouped_tile_m for cfg in auto_cfgs} == {0, 64}
        # Direct arm pins grouped_tile_m=0 and scales rp2_stride to exceed M*top_k.
        assert all(
            cfg.grouped_tile_m == 0
            and cfg.direct_tile_m == 0
            and cfg.rp2_stride == expected_direct_stride
            for cfg in direct_cfgs
        )
        assert {cfg.fc1_warps for cfg in direct_cfgs} == {4, 8}
        assert {cfg.fc1_pipeline_stages for cfg in direct_cfgs} == {2, 3}
        for cfg in choices:
            P8_TUNING.validate_config(q, cfg, _SM121_48)

    q33 = _make_query(num_tokens=33)
    c33 = [cfg for _, cfg in P8_TUNING.choices(q33, _SM121_48)]
    assert {cfg.arm for cfg in c33} == {"auto"}
    assert len(c33) == 6

    # GLM-5.3 (csf=False, e4m3, K=8) on 48-SM SM121: direct_tile_m in (0, 32) ->
    # 6 grouped + 24 direct = 30, and rp2_stride steps to 256 at M=24 (24*8=192)
    # and 320 at M=32 (32*8=256).
    for tokens, expected_direct_stride in ((18, 192), (24, 256), (32, 320)):
        q = _make_query(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=tokens,
            csf_inline_scales=False,
            alphabet="e4m3",
        )
        choices = [cfg for _, cfg in P8_TUNING.choices(q, _SM121_48)]
        auto_cfgs = [cfg for cfg in choices if cfg.arm == "auto"]
        direct_cfgs = [cfg for cfg in choices if cfg.arm == "direct"]
        assert len(auto_cfgs) == 6
        assert len(direct_cfgs) == 24
        assert len(choices) == 30
        assert all(cfg.rp2_stride == 192 for cfg in auto_cfgs)
        assert all(cfg.rp2_stride == expected_direct_stride for cfg in direct_cfgs)
        assert {cfg.direct_tile_m for cfg in direct_cfgs} == {0, 32}
        for cfg in choices:
            P8_TUNING.validate_config(q, cfg, _SM121_48)


def test_default_config_and_full_space_invariants() -> None:
    """default_config keeps arm='auto', stays in choices, and validate_config guards edge cases."""
    devices = (_SM121_48, _SM121_44, _SM121_40, _SM120, _SM103, None)
    for tokens in (1, 16, 17, 20, 24, 32, 33, 160, 512):
        for direct_tokens in (0, 1, 16, 24):
            for csf in (False, True):
                for grouped_pin in (0, 32):
                    for mac_pin in (0, 32):
                        for effort in ("off", "default", "audit"):
                            q = _make_query(
                                num_tokens=tokens,
                                direct_tokens=direct_tokens,
                                csf_inline_scales=csf,
                                alphabet="e2m1" if csf else "e4m3",
                                grouped_tile_pin=grouped_pin,
                                mac_pin=mac_pin,
                                autotune_effort=effort,
                            )
                            for dev in devices:
                                cfg = P8_TUNING.default_config(q, dev)
                                assert cfg.arm == "auto"
                                P8_TUNING.validate_config(q, cfg, dev)
                                choices = [c for _, c in P8_TUNING.choices(q, dev)]
                                assert cfg in choices
                                if effort == "off":
                                    assert choices == [cfg]
                                if (
                                    direct_tokens <= 1
                                    or tokens <= direct_tokens
                                    or tokens > 32
                                ):
                                    assert {c.arm for c in choices} == {"auto"}

    # validate_config rejects invalid direct overrides and accepts legal grouped overrides.
    for bad_tokens in (0, -1):
        with pytest.raises(ValueError, match="at least one row"):
            P8_TUNING.validate_config(
                _make_query(num_tokens=bad_tokens, direct_tokens=16),
                P8LaunchConfig(arm="direct"),
                _SM121_48,
            )
    with pytest.raises(ValueError, match="small_m_scheduler=True"):
        P8_TUNING.validate_config(
            _make_query(num_tokens=8, direct_tokens=0),
            P8LaunchConfig(arm="direct"),
            _SM121_48,
        )
    with pytest.raises(ValueError, match="p8_input_rowpack=True"):
        P8_TUNING.validate_config(
            _make_query(num_tokens=4, direct_tokens=1),
            P8LaunchConfig(arm="direct"),
            _SM121_48,
        )
    with pytest.raises(ValueError, match=f"at most {P8_MAX_DIRECT_TOKENS}"):
        P8_TUNING.validate_config(
            _make_query(num_tokens=P8_MAX_DIRECT_TOKENS + 1, direct_tokens=16),
            P8LaunchConfig(arm="direct", rp2_stride=1280),
            _SM121_48,
        )
    with pytest.raises(ValueError, match="hidden_size % 512 == 0"):
        P8_TUNING.validate_config(
            _make_query(num_tokens=20, hidden_size=256),
            P8LaunchConfig(arm="direct"),
            _SM121_48,
        )
    with pytest.raises(ValueError, match="RP2 carrier stride 192 must exceed the 192"):
        P8_TUNING.validate_config(
            _make_query(num_tokens=32, top_k=6, direct_tokens=16),
            P8LaunchConfig(arm="direct", rp2_stride=192),
            _SM121_48,
        )
    P8_TUNING.validate_config(
        _make_query(num_tokens=32, top_k=6, direct_tokens=16),
        P8LaunchConfig(arm="direct", rp2_stride=256),
        _SM121_48,
    )
    P8_TUNING.validate_config(
        _make_query(num_tokens=8, top_k=8, direct_tokens=16),
        P8LaunchConfig(arm="grouped", rp2_stride=192),
        _SM121_48,
    )


def test_p8_tunable_arm_direct_crossover_parity_and_cudagraph_cuda() -> None:
    """arm='direct' matches arm='auto' (grouped) across M=18..32 and under CUDAGraph replay."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk = 128, 2048, 512, 6
    rates = ("k2", "p25", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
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

    for tokens in (18, 20, 24, 28, 32):
        cfg_auto = P8LaunchConfig(arm="auto", rp2_stride=192)
        cfg_direct = P8LaunchConfig(
            arm="direct",
            fc1_warps=8,
            rp2_stride=default_rp2_stride(tokens * topk),
        )
        assert select_arm(rt.launch_spec(cfg_auto), tokens) == (True, False)
        assert select_arm(rt.launch_spec(cfg_direct), tokens) == (True, True)

        for cfg in (cfg_auto, cfg_direct):
            progs = compile_p8_programs(
                rt.launch_spec(cfg), tokens, torch.cuda.current_device()
            )
            rt.install_compiled_programs(progs, tokens, cfg)

        torch.manual_seed(3000 + tokens)
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = (
            torch.stack(
                [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)]
            )
            .to(torch.int32)
            .contiguous()
        )
        w = torch.softmax(
            torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
        ).contiguous()
        (sp_auto,) = rt.scratch_specs(dev, tokens, cfg_auto)
        (sp_direct,) = rt.scratch_specs(dev, tokens, cfg_direct)
        scr_auto = torch.full((sp_auto.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
        scr_direct = torch.full(
            (sp_direct.nbytes,), 0x5A, dtype=torch.uint8, device=dev
        )
        out_auto = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        out_direct = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )

        rt(x, w, ids, out_auto, scratch=scr_auto, config=cfg_auto)
        rt(x, w, ids, out_direct, scratch=scr_direct, config=cfg_direct)
        torch.cuda.synchronize()

        assert torch.isfinite(out_auto).all(), f"non-finite auto output at M={tokens}"
        assert torch.isfinite(out_direct).all(), (
            f"non-finite direct output at M={tokens}"
        )
        cos = torch.nn.functional.cosine_similarity(
            out_auto.float().flatten(), out_direct.float().flatten(), dim=0
        ).item()
        assert cos >= 0.9985, f"M={tokens} arm='direct' vs arm='auto' cosine={cos:.6f}"

        # Verify CUDA graph capture and replay on fresh inputs at M=24 (stride=192)
        # and M=32 (stride=256).
        if tokens in (24, 32):
            g_x = x.clone()
            g_w = w.clone()
            g_ids = ids.clone()
            g_out = torch.full_like(x, float("nan"))
            g_scr = torch.full((sp_direct.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
            # Warmup on side stream before capture
            stream = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(stream):
                rt(g_x, g_w, g_ids, g_out, scratch=g_scr, config=cfg_direct)
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                rt(g_x, g_w, g_ids, g_out, scratch=g_scr, config=cfg_direct)
            stream.synchronize()

            # Mutate inputs, poison output with NaN, replay graph, and check bit-identity.
            torch.manual_seed(4000 + tokens)
            x2 = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
            ids2 = (
                torch.stack(
                    [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)]
                )
                .to(torch.int32)
                .contiguous()
            )
            w2 = torch.softmax(
                torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
            ).contiguous()
            g_x.copy_(x2)
            g_ids.copy_(ids2)
            g_w.copy_(w2)
            g_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()

            eager_out = torch.full_like(x2, float("nan"))
            rt(x2, w2, ids2, eager_out, scratch=scr_direct, config=cfg_direct)
            torch.cuda.synchronize()
            assert torch.isfinite(g_out).all()
            assert torch.equal(g_out.view(torch.int16), eager_out.view(torch.int16)), (
                f"CUDAGraph replay mismatch at M={tokens}"
            )


def test_p8_tunable_arm_non_csf_e4m3_direct_and_grouped_override_cuda() -> None:
    """Non-CSF E4M3 K=8 supports arm='direct' at M=18,24 (stride=192,256) and arm='grouped' at M=8."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk = 64, 2048, 512, 8
    rates = ("k2", "p25", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e4m3",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=False,
        rp2_direct_max_tokens=16,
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

    cases = (
        (
            18,
            P8LaunchConfig(arm="auto"),
            P8LaunchConfig(arm="direct", rp2_stride=192),
            False,
            True,
        ),
        (
            24,
            P8LaunchConfig(arm="auto"),
            P8LaunchConfig(arm="direct", rp2_stride=256),
            False,
            True,
        ),
        (8, P8LaunchConfig(arm="auto"), P8LaunchConfig(arm="grouped"), True, False),
    )
    for tokens, cfg_auto, cfg_alt, auto_small_m, alt_small_m in cases:
        assert select_arm(rt.launch_spec(cfg_auto), tokens) == (True, auto_small_m)
        assert select_arm(rt.launch_spec(cfg_alt), tokens) == (True, alt_small_m)
        for cfg in (cfg_auto, cfg_alt):
            progs = compile_p8_programs(
                rt.launch_spec(cfg), tokens, torch.cuda.current_device()
            )
            rt.install_compiled_programs(progs, tokens, cfg)

        torch.manual_seed(5000 + tokens)
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = (
            torch.stack(
                [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)]
            )
            .to(torch.int32)
            .contiguous()
        )
        w = torch.softmax(
            torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
        ).contiguous()
        (sp_auto,) = rt.scratch_specs(dev, tokens, cfg_auto)
        (sp_alt,) = rt.scratch_specs(dev, tokens, cfg_alt)
        out_auto = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        out_alt = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        rt(
            x,
            w,
            ids,
            out_auto,
            scratch=torch.full((sp_auto.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
            config=cfg_auto,
        )
        rt(
            x,
            w,
            ids,
            out_alt,
            scratch=torch.full((sp_alt.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
            config=cfg_alt,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_auto).all() and torch.isfinite(out_alt).all()
        cos = torch.nn.functional.cosine_similarity(
            out_auto.float().flatten(), out_alt.float().flatten(), dim=0
        ).item()
        assert cos >= 0.9985, (tokens, cfg_alt, cos)


def test_p8_tunable_arm_end_to_end_autotuner_race_cuda(tmp_path) -> None:
    """PreparationSession races both arm='auto' (grouped) and arm='direct' in the crossover band."""
    dev = _require_sm12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource
    from b12x.moe.fused_moe import trellismx
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from b12x.tools.tuning_ledger import load_records as load_ledger_records
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk, tokens = 128, 2048, 512, 6, 20
    rates = ("k2", "p25", "k3", "k4")
    host_tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    dev_tensors = {name: t.to(dev) for name, t in host_tensors.items()}
    prepared = trellismx.prepare_trellismx_experts(
        dev_tensors,
        metadata,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        device=dev,
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
    )
    runtime = P8NativeTPMoE(
        P8TensorSource(host_tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    attached = attach_trellismx_p8_runtime(prepared, runtime)

    cap = moe.ExecutionCapacity(
        max_tokens=tokens,
        top_k=topk,
        route_num_experts=0,
        warmup_token_counts=(),
    )
    plan = moe.plan_execution(experts=attached, capacity=cap)
    identity = detect_device(dev).identity
    candidates = [cfg for _, cfg in plan.contract.choices(plan.query, identity)]
    assert {"auto", "direct"} == {cfg.arm for cfg in candidates}
    sm_count = int(identity.sm_count)
    expected_mac_count = (
        len({0, max(1, sm_count // 2), max(1, 3 * sm_count // 4)} - {sm_count})
        if sm_count <= 64
        else (4 if sm_count <= 128 else 2)
    )
    assert len(candidates) == 6 * expected_mac_count

    torch.manual_seed(6000)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    def make_call(state):
        scratch = tuple(
            torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=dev)
            for spec in state.scratch.scratch_specs()
        )
        out = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        binding = state.bind(
            a=x,
            topk_ids=ids,
            topk_weights=w,
            output=out,
            scratch=scratch,
            input_scales_static=True,
        )
        return PreparedCall(
            run=binding.run,
            output=binding.output,
            produce=lambda: None,
            benchmark_producers=(),
        )

    cache_dir = tmp_path / "p8_arm_race_cache"
    with PreparationSession(
        device=dev, autotune=True, compile_workers=0, cache_dir=cache_dir
    ) as session:
        assert session.autotune
        result = session.prepare(
            (
                plan.request(
                    name="p8-tunable-arm-crossover-race",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        assert result.cache_hits == 0
        assert result.benchmarked_candidates == len(candidates)
        assert plan.selection.config in candidates

        (record,) = [
            item
            for item in load_ledger_records(cache_dir)
            if item["request"] == "p8-tunable-arm-crossover-race"
        ]
        assert record["rejected"] == []
        raced_arms = {item["config"]["arm"] for item in record["candidates"]}
        assert raced_arms == {"auto", "direct"}
        assert record["coverage"]["measured_count"] == len(candidates)

        # Verify the prepared winning plan executes cleanly and matches arm="auto".
        win_scratch = tuple(
            torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=dev)
            for spec in plan.scratch_specs()
        )
        win_out = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        win_binding = moe.bind(
            plan,
            a=x,
            topk_ids=ids,
            topk_weights=w,
            output=win_out,
            scratch=win_scratch,
            input_scales_static=True,
        )
        moe.run(binding=win_binding)

        ref_plan = moe.plan_execution(
            experts=attached,
            capacity=cap,
            override=P8LaunchConfig(arm="auto"),
        )
        ref_scratch = tuple(
            torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=dev)
            for spec in ref_plan.scratch_specs()
        )
        ref_out = torch.full(
            (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
        )
        ref_binding = moe.bind(
            ref_plan,
            a=x,
            topk_ids=ids,
            topk_weights=w,
            output=ref_out,
            scratch=ref_scratch,
            input_scales_static=True,
        )
        moe.run(binding=ref_binding)
        torch.cuda.synchronize()

        assert torch.isfinite(win_out).all() and torch.isfinite(ref_out).all()
        cos = torch.nn.functional.cosine_similarity(
            win_out.float().flatten(), ref_out.float().flatten(), dim=0
        ).item()
        assert cos >= 0.9985, (plan.selection.config, cos)


def test_p8_direct_cooperative_phase0_grid_stride_mac1_cuda() -> None:
    """Cooperative direct-arm Phase 0 handles M*top_k > frontend_clusters*192 (mac=1).

    At M=32, top_k=8 with direct_tile_m=32 (which takes the cooperative
    MoEDynamicKernelBackend Phase-0 path instead of standalone P8DecodePrologueRP2Kernel)
    and mac=1 (frontend_clusters=1, flat_stride=192 < total_pairs=256), Phase 0 must
    grid-stride across all 256 routes so tokens 24..31 are populated and token 0 is not
    clobbered by dropped routes.
    """
    dev = _require_sm12x()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk, tokens = 64, 2048, 512, 8, 32
    rates = ("k2", "p25", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e4m3",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=False,
        rp2_direct_max_tokens=16,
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

    cfg_direct = P8LaunchConfig(
        arm="direct",
        direct_tile_m=32,
        rp2_stride=default_rp2_stride(tokens * topk),
        mac=1,
    )
    cfg_grouped = P8LaunchConfig(arm="grouped")
    assert cfg_direct.rp2_stride == 320
    assert select_arm(rt.launch_spec(cfg_direct), tokens) == (True, True)
    assert select_arm(rt.launch_spec(cfg_grouped), tokens) == (True, False)

    for cfg in (cfg_direct, cfg_grouped):
        progs = compile_p8_programs(
            rt.launch_spec(cfg), tokens, torch.cuda.current_device()
        )
        rt.install_compiled_programs(progs, tokens, cfg)

    torch.manual_seed(7032)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()
    (sp_direct,) = rt.scratch_specs(dev, tokens, cfg_direct)
    (sp_grouped,) = rt.scratch_specs(dev, tokens, cfg_grouped)
    out_direct = torch.full(
        (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
    )
    out_grouped = torch.full(
        (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
    )
    rt(
        x,
        w,
        ids,
        out_direct,
        scratch=torch.full((sp_direct.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_direct,
    )
    rt(
        x,
        w,
        ids,
        out_grouped,
        scratch=torch.full((sp_grouped.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_grouped,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_direct).all(), "non-finite direct output at M=32 mac=1"
    assert torch.isfinite(out_grouped).all(), "non-finite grouped output at M=32"
    # Verify every token individually, especially token 0 (previously clobbered) and
    # tokens 24..31 (routes 192..255, previously dropped by single-pass Phase 0).
    for tok in range(tokens):
        cos_tok = torch.nn.functional.cosine_similarity(
            out_direct[tok].float(), out_grouped[tok].float(), dim=0
        ).item()
        assert cos_tok >= 0.998, f"token {tok} cosine={cos_tok:.6f}"


def test_p8_tunable_arm_direct_override_plan_m32_cuda() -> None:
    """Direct-arm Plan override at M=32 materializes, sizes rp2_stride=256 scratch, and matches auto."""
    dev = _require_sm12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource
    from b12x.moe.fused_moe import trellismx
    from b12x.moe.fused_moe.trellismx_p8 import attach_trellismx_p8_runtime
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk, tokens = 128, 2048, 512, 6, 32
    rates = ("k2", "p25", "k3", "k4")
    host_tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    dev_tensors = {name: t.to(dev) for name, t in host_tensors.items()}
    prepared = trellismx.prepare_trellismx_experts(
        dev_tensors,
        metadata,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        device=dev,
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
    )
    runtime = P8NativeTPMoE(
        P8TensorSource(host_tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    attached = attach_trellismx_p8_runtime(prepared, runtime)

    cap = moe.ExecutionCapacity(
        max_tokens=tokens,
        top_k=topk,
        route_num_experts=0,
        warmup_token_counts=(),
    )
    direct_override = P8LaunchConfig(
        arm="direct",
        fc1_warps=8,
        rp2_stride=default_rp2_stride(tokens * topk),
    )
    assert direct_override.rp2_stride == 256
    direct_plan = moe.plan_execution(
        experts=attached,
        capacity=cap,
        override=direct_override,
    )
    auto_plan = moe.plan_execution(
        experts=attached,
        capacity=cap,
        override=P8LaunchConfig(arm="auto"),
    )
    assert direct_plan.scratch_specs() == runtime.scratch_specs(
        runtime.device, tokens, direct_override
    )

    torch.manual_seed(8032)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    direct_out = torch.full(
        (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
    )
    auto_out = torch.full(
        (tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev
    )
    direct_binding = moe.bind(
        direct_plan,
        a=x,
        topk_ids=ids,
        topk_weights=w,
        output=direct_out,
        scratch=tuple(
            torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=dev)
            for spec in direct_plan.scratch_specs()
        ),
        input_scales_static=True,
    )
    auto_binding = moe.bind(
        auto_plan,
        a=x,
        topk_ids=ids,
        topk_weights=w,
        output=auto_out,
        scratch=tuple(
            torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=dev)
            for spec in auto_plan.scratch_specs()
        ),
        input_scales_static=True,
    )
    moe.run(binding=direct_binding)
    moe.run(binding=auto_binding)
    torch.cuda.synchronize()
    assert direct_plan.selection.config == direct_override
    assert auto_plan.selection.config == P8LaunchConfig(arm="auto")

    assert torch.isfinite(direct_out).all() and torch.isfinite(auto_out).all()
    cos = torch.nn.functional.cosine_similarity(
        direct_out.float().flatten(), auto_out.float().flatten(), dim=0
    ).item()
    assert cos >= 0.9985, f"M=32 Plan direct override cosine={cos:.6f}"
