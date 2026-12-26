"""CPU contract and SM12x CUDA-graph parity tests for paged extend knobs and active-SM sizing."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils.device import limit_active_sm_count
from b12x.attention import paged
from b12x.attention.paged import (
    _forward,
    _tuning,
    merge,
    planner,
    traits,
)
from b12x.attention.paged._controls import paged_controls
from b12x.attention.paged._scratch import (
    B12XPagedAttentionScratchCaps,
    make_compile_bindings,
    variant_key,
)
from b12x.attention.paged.forward_extend_generic import PagedExtendForwardKernel
from b12x.attention.paged.planner import (
    _graph_max_batch_size_if_split,
    _h256_gqa8_decode_chunk_budget,
    _h256_one_wave_decode_chunk_budget,
    use_paged_extend_fp8_pv_repack,
)
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention.paged.traits import (
    select_paged_forward_traits,
    select_paged_forward_traits_from_plan,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
    require_prepared,
)
from b12x.preparation.tuning import ParameterBinding

from ..conftest import require_b12x

SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
SM121_32_GC = DeviceIdentity("nvidia", (12, 1), 32, "NVIDIA GB10 32SM GreenCtx")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090 170SM")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 188SM")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "SM103 148SM")

ALL_SM12X_DEVICES = (
    SM121_40,
    SM121_44,
    SM121_48,
    SM121_32_GC,
    SM120_170,
    SM120_188,
)


def _mock_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity | None,
) -> None:
    capability = (12, 0) if device is None else device.compute_capability
    sm_count = 188 if device is None else device.sm_count
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            multi_processor_count=sm_count,
            shared_memory_per_multiprocessor=102400,
            shared_memory_per_block_optin=101376,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: capability,
    )


def _extend_query(**changes) -> _tuning.GqaQuery:
    return replace(
        _tuning.GqaQuery(
            device="cuda:0",
            mode="extend",
            q_dtype="bfloat16",
            kv_dtype="bfloat16",
            q_heads=24,
            kv_heads=4,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=64,
            kv_cache_layout="separate",
            batch_size=1,
            query_len=2048,
            cache_tokens=8192,
            window_left=-1,
            requested_graph_ctas_per_sm=2,
            requested_max_work_items=None,
            requested_max_partial_rows=0,
            force_split_kv=False,
            abi=FrozenMapping(),
            controls=FrozenMapping(),
            autotune_effort="default",
        ),
        **changes,
    )


def _bf16_extend_plan(*, total_q: int, kv_chunk_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        mode="extend",
        enable_cuda_graph=True,
        split_kv=False,
        msa_block_sparse=False,
        window_left=-1,
        page_size=64,
        cta_tile_q=64,
        head_dim_qk=256,
        head_dim_vo=256,
        num_q_heads=24,
        num_kv_heads=4,
        gqa_group_size=6,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        total_q=total_q,
        num_qo_tiles=(total_q * 6 + 63) // 64,
        kv_chunk_size=kv_chunk_size,
        page_table_shape=(1, max(kv_chunk_size // 64, 1)),
        device=torch.device("cuda", 0),
    )


def _fp8_extend_plan(*, num_qo_tiles: int, num_kv_heads: int = 4) -> SimpleNamespace:
    return SimpleNamespace(
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        cta_tile_q=64,
        window_left=-1,
        msa_block_sparse=False,
        num_qo_tiles=num_qo_tiles,
        num_kv_heads=num_kv_heads,
        device=torch.device("cuda", 0),
    )


@pytest.mark.cpu_only
def test_tuning_contract_exposes_compile_bound_extend_knobs_and_bumped_versions() -> (
    None
):
    assert _tuning.TUNING.query_schema_version == 24
    assert _tuning.TUNING.config_schema_version == 23
    assert _tuning.TUNING.candidate_contract_version == 10
    knobs_by_name = {knob.name: knob for knob in _tuning.TUNING.knobs}
    assert "extend_bf16_wide_tile" in knobs_by_name
    assert "extend_fp8_pv_repack" in knobs_by_name
    assert knobs_by_name["extend_bf16_wide_tile"].binding is ParameterBinding.COMPILE
    assert knobs_by_name["extend_fp8_pv_repack"].binding is ParameterBinding.COMPILE
    assert knobs_by_name["extend_bf16_wide_tile"].when == FrozenMapping(
        {"force_split_kv": False}
    )
    assert knobs_by_name["extend_bf16_wide_tile"].otherwise is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", ALL_SM12X_DEVICES)
@pytest.mark.parametrize(
    ("query_len", "cache_tokens"),
    [
        (4096, 12288),
        (4096, 16384),
    ],
)
def test_extend_bf16_wide_tile_races_false_true_and_preserves_effort_off(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
    query_len: int,
    cache_tokens: int,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    query = _extend_query(
        kv_dtype="bfloat16",
        query_len=query_len,
        cache_tokens=cache_tokens,
        requested_graph_ctas_per_sm=None,
    )
    default_cfg = _tuning.TUNING.default_config(query, device)
    _tuning.TUNING.validate_config(query, default_cfg, device)
    assert isinstance(default_cfg.extend_bf16_wide_tile, bool)
    assert default_cfg.extend_fp8_pv_repack is None

    # Effort="off" yields only the existing heuristic singleton.
    off_query = replace(query, autotune_effort="off")
    off_configs = [cfg for _, cfg in _tuning.TUNING.choices(off_query, device)]
    assert off_configs == [default_cfg]

    # Default and audit race both (False, True) and retain default_config.
    default_configs = [cfg for _, cfg in _tuning.TUNING.choices(query, device)]
    audit_query = replace(query, autotune_effort="audit")
    audit_configs = [cfg for _, cfg in _tuning.TUNING.choices(audit_query, device)]

    assert default_cfg in default_configs
    assert set(default_configs) <= set(audit_configs)
    assert {cfg.extend_bf16_wide_tile for cfg in default_configs} == {False, True}
    assert {cfg.extend_bf16_wide_tile for cfg in audit_configs} == {False, True}
    assert {cfg.extend_fp8_pv_repack for cfg in default_configs} == {None}
    for cfg in default_configs:
        _tuning.TUNING.validate_config(query, cfg, device)

    # Confirm the default matches the traits N16/N32 heuristic on this SM count.
    plan = _bf16_extend_plan(total_q=query_len, kv_chunk_size=cache_tokens)
    expected_wide = select_paged_forward_traits_from_plan(plan).cta_tile_kv == 32
    assert default_cfg.extend_bf16_wide_tile is expected_wide


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", ALL_SM12X_DEVICES)
@pytest.mark.parametrize("query_len", [512, 4096, 8192])
def test_extend_fp8_pv_repack_races_false_true_and_preserves_effort_off(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
    query_len: int,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    query = _extend_query(
        kv_dtype="float8_e4m3fn",
        query_len=query_len,
        cache_tokens=16384,
        requested_graph_ctas_per_sm=None,
    )
    default_cfg = _tuning.TUNING.default_config(query, device)
    _tuning.TUNING.validate_config(query, default_cfg, device)
    assert default_cfg.extend_bf16_wide_tile is None
    assert isinstance(default_cfg.extend_fp8_pv_repack, bool)

    off_query = replace(query, autotune_effort="off")
    off_configs = [cfg for _, cfg in _tuning.TUNING.choices(off_query, device)]
    assert off_configs == [default_cfg]

    default_configs = [cfg for _, cfg in _tuning.TUNING.choices(query, device)]
    audit_configs = [
        cfg
        for _, cfg in _tuning.TUNING.choices(
            replace(query, autotune_effort="audit"), device
        )
    ]
    assert default_cfg in default_configs
    assert set(default_configs) <= set(audit_configs)
    assert {cfg.extend_fp8_pv_repack for cfg in default_configs} == {False, True}
    assert {cfg.extend_fp8_pv_repack for cfg in audit_configs} == {False, True}
    assert {cfg.extend_bf16_wide_tile for cfg in default_configs} == {None}
    for cfg in default_configs:
        _tuning.TUNING.validate_config(query, cfg, device)

    num_qo_tiles = (query_len * 6 + 63) // 64
    expected_repack = use_paged_extend_fp8_pv_repack(
        _fp8_extend_plan(num_qo_tiles=num_qo_tiles),
        resident_ctas_per_sm=2,
        num_sms=device.sm_count,
    )
    assert default_cfg.extend_fp8_pv_repack is expected_repack


@pytest.mark.cpu_only
@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("device", [SM103_148, None])
def test_sm103_and_device_none_keep_extend_knobs_none(
    monkeypatch: pytest.MonkeyPatch,
    kv_dtype: str,
    device: DeviceIdentity | None,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    query = _extend_query(
        kv_dtype=kv_dtype,
        requested_graph_ctas_per_sm=2,
    )
    default_cfg = _tuning.TUNING.default_config(query, device)
    _tuning.TUNING.validate_config(query, default_cfg, device)
    assert default_cfg.extend_bf16_wide_tile is None
    assert default_cfg.extend_fp8_pv_repack is None

    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        configs = [cfg for _, cfg in _tuning.TUNING.choices(active, device)]
        assert default_cfg in configs
        assert {cfg.extend_bf16_wide_tile for cfg in configs} == {None}
        assert {cfg.extend_fp8_pv_repack for cfg in configs} == {None}


@pytest.mark.cpu_only
def test_extend_knobs_stay_none_on_ineligible_modes_and_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)
    ineligible_queries = (
        _extend_query(mode="decode", query_len=1),
        _extend_query(mode="verify", query_len=4),
        _extend_query(head_dim_qk=128, head_dim_vo=128),
        _extend_query(
            kv_dtype="bfloat16",
            force_split_kv=True,
            requested_max_partial_rows=1024,
        ),
        _extend_query(kv_dtype="float8_e4m3fn", page_size=128),
        _extend_query(kv_dtype="float8_e4m3fn", window_left=511),
        _extend_query(
            kv_dtype="float8_e4m3fn",
            abi=FrozenMapping({"relative_attention_bias": {"shape": (1, 1, 1)}}),
        ),
        _extend_query(
            kv_dtype="float8_e4m3fn",
            controls=FrozenMapping(
                {"B12X_PAGED_EXTEND_QWEN_FP8_QK_QUARTER_REPACK": "0"}
            ),
        ),
        _extend_query(
            kv_dtype="float8_e4m3fn",
            controls=FrozenMapping({"B12X_TURBO_ATTN": "1"}),
        ),
        _extend_query(
            kv_dtype="bfloat16",
            abi=FrozenMapping({"q2k_indices": {"shape": (4, 16, 16)}}),
        ),
    )
    for query in ineligible_queries:
        default_cfg = _tuning.TUNING.default_config(query, SM121_48)
        assert default_cfg.extend_bf16_wide_tile is None
        assert default_cfg.extend_fp8_pv_repack is None
        configs = [cfg for _, cfg in _tuning.TUNING.choices(query, SM121_48)]
        assert default_cfg in configs
        assert {cfg.extend_bf16_wide_tile for cfg in configs} == {None}
        assert {cfg.extend_fp8_pv_repack for cfg in configs} == {None}


@pytest.mark.cpu_only
def test_extend_bf16_when_force_split_is_unpinned_gates_wide_tile_to_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)
    query = _extend_query(
        kv_dtype="bfloat16",
        force_split_kv=None,
        requested_max_partial_rows=None,
        requested_graph_ctas_per_sm=2,
    )
    default_cfg = _tuning.TUNING.default_config(query, SM121_48)
    choices = list(_tuning.TUNING.choices(query, SM121_48))
    configs = [cfg for _, cfg in choices]
    assert default_cfg in configs
    direct_wide_values = {
        cfg.extend_bf16_wide_tile for cfg in configs if cfg.max_partial_rows == 0
    }
    split_wide_values = {
        cfg.extend_bf16_wide_tile for cfg in configs if cfg.max_partial_rows > 0
    }
    assert direct_wide_values == {False, True}
    assert split_wide_values == {None}


@pytest.mark.cpu_only
def test_extend_knobs_respect_env_var_pins_and_reject_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)

    q_n16 = _extend_query(
        kv_dtype="bfloat16",
        controls=FrozenMapping(
            {"B12X_PAGED_EXTEND_BF16_N16": "1", "B12X_PAGED_EXTEND_BF16_N32": "1"}
        ),
    )
    cfg_n16 = _tuning.TUNING.default_config(q_n16, SM121_48)
    assert cfg_n16.extend_bf16_wide_tile is False
    assert {
        cfg.extend_bf16_wide_tile for _, cfg in _tuning.TUNING.choices(q_n16, SM121_48)
    } == {False}
    with pytest.raises(ValueError, match="pinned control"):
        _tuning.TUNING.validate_config(
            q_n16, replace(cfg_n16, extend_bf16_wide_tile=True), SM121_48
        )

    q_n32 = _extend_query(
        kv_dtype="bfloat16",
        controls=FrozenMapping({"B12X_PAGED_EXTEND_BF16_N32": "1"}),
    )
    cfg_n32 = _tuning.TUNING.default_config(q_n32, SM121_48)
    assert cfg_n32.extend_bf16_wide_tile is True
    assert {
        cfg.extend_bf16_wide_tile for _, cfg in _tuning.TUNING.choices(q_n32, SM121_48)
    } == {True}
    with pytest.raises(ValueError, match="pinned control"):
        _tuning.TUNING.validate_config(
            q_n32, replace(cfg_n32, extend_bf16_wide_tile=False), SM121_48
        )

    for raw, expected in (("0", False), ("1", True)):
        q_fp8 = _extend_query(
            kv_dtype="float8_e4m3fn",
            controls=FrozenMapping({"B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK": raw}),
        )
        cfg_fp8 = _tuning.TUNING.default_config(q_fp8, SM121_48)
        assert cfg_fp8.extend_fp8_pv_repack is expected
        assert {
            cfg.extend_fp8_pv_repack
            for _, cfg in _tuning.TUNING.choices(q_fp8, SM121_48)
        } == {expected}
        with pytest.raises(ValueError, match="pinned control"):
            _tuning.TUNING.validate_config(
                q_fp8, replace(cfg_fp8, extend_fp8_pv_repack=not expected), SM121_48
            )


@pytest.mark.cpu_only
def test_gqa_config_from_config_backward_compat_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)
    query = _extend_query(kv_dtype="bfloat16")
    cfg = _tuning.TUNING.default_config(query, SM121_48)
    full_payload = cfg.to_dict()
    assert "extend_bf16_wide_tile" in full_payload
    assert "extend_fp8_pv_repack" in full_payload
    assert _tuning.GqaConfig.from_config(FrozenMapping(full_payload)) == cfg

    # Legacy payloads omitting both optional extend fields decode to None and validate.
    legacy_payload = {
        k: v
        for k, v in full_payload.items()
        if k not in ("extend_bf16_wide_tile", "extend_fp8_pv_repack")
    }
    legacy_cfg = _tuning.GqaConfig.from_config(FrozenMapping(legacy_payload))
    assert legacy_cfg.extend_bf16_wide_tile is None
    assert legacy_cfg.extend_fp8_pv_repack is None
    _tuning.TUNING.validate_config(query, legacy_cfg, SM121_48)
    _tuning.TUNING.validate_config(query, legacy_cfg, None)

    with pytest.raises(TypeError, match="extend_bf16_wide_tile"):
        _tuning.GqaConfig.from_config(
            FrozenMapping({**legacy_payload, "extend_bf16_wide_tile": 1})
        )
    with pytest.raises(TypeError, match="extend_fp8_pv_repack"):
        _tuning.GqaConfig.from_config(
            FrozenMapping({**legacy_payload, "extend_fp8_pv_repack": "true"})
        )
    with pytest.raises(ValueError, match="extend_bf16_wide_tile"):
        _tuning.TUNING.validate_config(
            query, replace(legacy_cfg, extend_bf16_wide_tile=True), SM103_148
        )
    with pytest.raises(ValueError, match="extend_fp8_pv_repack"):
        _tuning.TUNING.validate_config(
            query, replace(legacy_cfg, extend_fp8_pv_repack=True), SM121_48
        )


@pytest.mark.cpu_only
def test_compile_keys_and_lowering_wire_extend_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)

    # 1. Explicit tile override flips both short (N16 -> N32) and long (N32 -> N16).
    short_plan = _bf16_extend_plan(total_q=4096, kv_chunk_size=12288)
    long_plan = _bf16_extend_plan(total_q=4096, kv_chunk_size=13312)
    assert select_paged_forward_traits_from_plan(short_plan).cta_tile_kv == 16
    assert (
        select_paged_forward_traits_from_plan(
            short_plan, extend_bf16_wide_tile=True
        ).cta_tile_kv
        == 32
    )
    assert select_paged_forward_traits_from_plan(long_plan).cta_tile_kv == 32
    assert (
        select_paged_forward_traits_from_plan(
            long_plan, extend_bf16_wide_tile=False
        ).cta_tile_kv
        == 16
    )

    # 2. Explicit FP8 PV repack override flips both low-wave and high-wave plans.
    low_wave_fp8 = _fp8_extend_plan(num_qo_tiles=64)
    high_wave_fp8 = _fp8_extend_plan(num_qo_tiles=512)
    assert use_paged_extend_fp8_pv_repack(
        low_wave_fp8, resident_ctas_per_sm=2, num_sms=48
    )
    assert not use_paged_extend_fp8_pv_repack(
        low_wave_fp8, resident_ctas_per_sm=2, num_sms=48, override=False
    )
    assert not use_paged_extend_fp8_pv_repack(
        high_wave_fp8, resident_ctas_per_sm=2, num_sms=48
    )
    assert use_paged_extend_fp8_pv_repack(
        high_wave_fp8, resident_ctas_per_sm=2, num_sms=48, override=True
    )

    # 3. forward_extend_generic reads declaration-scoped paged_controls for PV repack.
    fp8_traits = select_paged_forward_traits(
        cta_tile_q=64,
        head_dim_qk=256,
        head_dim_vo=256,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        device=torch.device("cuda", 0),
    )
    import cutlass

    with paged_controls({"B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK": "0"}):
        k_off = PagedExtendForwardKernel(
            cutlass.BFloat16,
            cutlass.Float8E4M3FN,
            cutlass.Uint8,
            cutlass.BFloat16,
            traits=fp8_traits,
            use_native_fp8_qk=False,
            use_native_fp8_pv=False,
            enable_paged_kv_tma=True,
            page_size=64,
            use_fp8_pv_repack=True,
        )
    with paged_controls({"B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK": None}):
        k_override_true = PagedExtendForwardKernel(
            cutlass.BFloat16,
            cutlass.Float8E4M3FN,
            cutlass.Uint8,
            cutlass.BFloat16,
            traits=fp8_traits,
            use_native_fp8_qk=False,
            use_native_fp8_pv=False,
            enable_paged_kv_tma=True,
            page_size=64,
            use_fp8_pv_repack=True,
        )
        k_override_false = PagedExtendForwardKernel(
            cutlass.BFloat16,
            cutlass.Float8E4M3FN,
            cutlass.Uint8,
            cutlass.BFloat16,
            traits=fp8_traits,
            use_native_fp8_qk=False,
            use_native_fp8_pv=False,
            enable_paged_kv_tma=True,
            page_size=64,
            use_fp8_pv_repack=False,
        )
    assert k_off.use_qwen_fp8_pv_repack is False
    assert k_override_true.use_qwen_fp8_pv_repack is True
    assert k_override_false.use_qwen_fp8_pv_repack is False

    # 4. variant_key and paged_attention_forward route both knobs end-to-end.
    def _make_extend_operands(kv_dtype_name: str) -> FrozenMapping:
        return FrozenMapping(
            {
                "operands": FrozenMapping(
                    {
                        "q": {
                            "shape": (256, 24, 256),
                            "strides": (24 * 256, 256, 1),
                            "dtype": "bfloat16",
                            "alignment": 16,
                        },
                        "k_cache": {
                            "shape": (32, 64, 4, 256),
                            "strides": (64 * 4 * 256, 4 * 256, 256, 1),
                            "dtype": kv_dtype_name,
                            "alignment": 16,
                        },
                        "v_cache": {
                            "shape": (32, 64, 4, 256),
                            "strides": (64 * 4 * 256, 4 * 256, 256, 1),
                            "dtype": kv_dtype_name,
                            "alignment": 16,
                        },
                        "output": {
                            "shape": (256, 24, 256),
                            "strides": (24 * 256, 256, 1),
                            "dtype": "bfloat16",
                            "alignment": 16,
                        },
                        "page_table": {
                            "shape": (1, 32),
                            "strides": (32, 1),
                            "dtype": "int32",
                            "alignment": 16,
                        },
                        "cache_seqlens": {
                            "shape": (1,),
                            "strides": (1,),
                            "dtype": "int32",
                            "alignment": 16,
                        },
                        "cu_seqlens_q": {
                            "shape": (2,),
                            "strides": (1,),
                            "dtype": "int32",
                            "alignment": 16,
                        },
                        **(
                            {
                                "k_descale": {
                                    "shape": (4,),
                                    "strides": (1,),
                                    "dtype": "float32",
                                    "alignment": 16,
                                },
                                "v_descale": {
                                    "shape": (4,),
                                    "strides": (1,),
                                    "dtype": "float32",
                                    "alignment": 16,
                                },
                            }
                            if kv_dtype_name == "float8_e4m3fn"
                            else {}
                        ),
                    }
                ),
                "controls": FrozenMapping(),
                "window_left": -1,
                "query_len": 256,
            }
        )

    class _StopAfterRouting(RuntimeError):
        pass

    bf16_caps = B12XPagedAttentionScratchCaps(
        device="cuda:0",
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        max_total_q=256,
        max_batch=1,
        max_page_table_width=32,
        num_cache_pages=32,
        max_work_items=64,
        max_partial_rows=0,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    bf16_inv = _make_extend_operands("bfloat16")
    bf16_query = _extend_query(kv_dtype="bfloat16", query_len=256, cache_tokens=32 * 64)
    bf16_base = _tuning.TUNING.default_config(bf16_query, SM121_48)
    cfg_n16 = replace(bf16_base, extend_bf16_wide_tile=False)
    cfg_n32 = replace(bf16_base, extend_bf16_wide_tile=True)
    b_n16 = next(
        iter(make_compile_bindings(bf16_caps, cfg_n16, bf16_inv, SM121_48).values())
    )
    b_n32 = next(
        iter(make_compile_bindings(bf16_caps, cfg_n32, bf16_inv, SM121_48).values())
    )
    assert variant_key(b_n16) != variant_key(b_n32)
    assert _tuning.TUNING.config_payload(cfg_n16) != _tuning.TUNING.config_payload(
        cfg_n32
    )

    from b12x._lib.compile_plan import compile_only_launches

    captured_specs: list[tuple[object, object]] = []

    def _capture_compile(kernel, *args, compile_spec=None, **_kwargs):
        captured_specs.append((kernel, compile_spec))
        raise _StopAfterRouting()

    monkeypatch.setattr(_forward, "b12x_compile", _capture_compile)
    monkeypatch.setattr(_forward, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for binding in (b_n16, b_n32):
        with (
            paged_controls({}),
            binding.q.fake_mode,
            compile_only_launches(),
            pytest.raises(_StopAfterRouting),
        ):
            _forward.paged_attention_forward(binding=binding, _compile_only=True)

    fp8_caps = replace(bf16_caps, kv_dtype=torch.float8_e4m3fn)
    fp8_inv = _make_extend_operands("float8_e4m3fn")
    fp8_query = _extend_query(
        kv_dtype="float8_e4m3fn", query_len=256, cache_tokens=32 * 64
    )
    fp8_base = _tuning.TUNING.default_config(fp8_query, SM121_48)
    cfg_repack_off = replace(fp8_base, extend_fp8_pv_repack=False)
    cfg_repack_on = replace(fp8_base, extend_fp8_pv_repack=True)
    cfg_repack_auto = replace(fp8_base, extend_fp8_pv_repack=None)
    b_fp8_off = next(
        iter(
            make_compile_bindings(fp8_caps, cfg_repack_off, fp8_inv, SM121_48).values()
        )
    )
    b_fp8_on = next(
        iter(make_compile_bindings(fp8_caps, cfg_repack_on, fp8_inv, SM121_48).values())
    )
    b_fp8_auto = next(
        iter(
            make_compile_bindings(fp8_caps, cfg_repack_auto, fp8_inv, SM121_48).values()
        )
    )
    assert variant_key(b_fp8_off) != variant_key(b_fp8_on)
    assert _tuning.TUNING.config_payload(
        cfg_repack_off
    ) != _tuning.TUNING.config_payload(cfg_repack_on)
    for binding, controls in (
        (b_fp8_off, {}),
        (b_fp8_on, {}),
        (b_fp8_auto, {"B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK": "0"}),
        (b_fp8_auto, {"B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK": "1"}),
        (b_fp8_on, {"B12X_PAGED_EXTEND_QWEN_FP8_QK_QUARTER_REPACK": "0"}),
    ):
        with (
            paged_controls(controls),
            binding.q.fake_mode,
            compile_only_launches(),
            pytest.raises(_StopAfterRouting),
        ):
            _forward.paged_attention_forward(binding=binding, _compile_only=True)

    assert len(captured_specs) == 7
    (
        (k_n16, spec_n16),
        (k_n32, spec_n32),
        (k_fp8_off, spec_fp8_off),
        (k_fp8_on, spec_fp8_on),
        (k_env_off, spec_env_off),
        (k_env_on, spec_env_on),
        (k_qk_off, spec_qk_off),
    ) = captured_specs
    for _, spec in captured_specs:
        assert spec.kernel_id == "attention.paged.forward"
        assert spec.version == 34

    assert (k_n16.traits.cta_tile_kv, k_n32.traits.cta_tile_kv) == (16, 32)
    assert spec_n16.hash_key != spec_n32.hash_key

    assert k_fp8_off.use_qwen_fp8_pv_repack is False
    assert k_fp8_on.use_qwen_fp8_pv_repack is True
    assert spec_fp8_off.hash_key != spec_fp8_on.hash_key
    assert spec_fp8_off.json_key != spec_fp8_on.json_key

    assert k_env_off.use_qwen_fp8_pv_repack is False
    assert k_env_on.use_qwen_fp8_pv_repack is True
    assert spec_env_off.hash_key == spec_fp8_off.hash_key
    assert spec_env_on.hash_key == spec_fp8_on.hash_key
    assert spec_env_off.hash_key != spec_env_on.hash_key

    assert k_qk_off.use_qwen_fp8_qk_quarter_repack is False
    assert k_qk_off.use_qwen_fp8_pv_repack is False
    assert spec_qk_off.hash_key != spec_fp8_off.hash_key
    assert spec_qk_off.hash_key != spec_fp8_on.hash_key


@pytest.mark.cpu_only
def test_extend_eligibility_matches_planner_cta_tile_q_and_cuda_graph_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)

    # packed_qo_len <= 32 -> cta_tile_q == 16 -> neither extend knob is eligible.
    for kv_dtype in ("bfloat16", "float8_e4m3fn"):
        for q_len in (3, 4, 5):
            q_short = _extend_query(kv_dtype=kv_dtype, batch_size=1, query_len=q_len)
            cfg = _tuning.TUNING.default_config(q_short, SM121_48)
            assert cfg.extend_bf16_wide_tile is None
            assert cfg.extend_fp8_pv_repack is None
            assert {
                (c.extend_bf16_wide_tile, c.extend_fp8_pv_repack)
                for _, c in _tuning.TUNING.choices(q_short, SM121_48)
            } == {(None, None)}
        # query_len=6 -> packed_qo_len=36 > 32 -> cta_tile_q == 64 -> eligible.
        q_ok = _extend_query(kv_dtype=kv_dtype, batch_size=1, query_len=6)
        configs_ok = [c for _, c in _tuning.TUNING.choices(q_ok, SM121_48)]
        if kv_dtype == "bfloat16":
            assert {c.extend_bf16_wide_tile for c in configs_ok} == {False, True}
        else:
            assert {c.extend_fp8_pv_repack for c in configs_ok} == {False, True}

    # Batched graph extend: batch=8, total_q=12, g=6 -> max_qo_len=(12-8+1)*6=30 <= 32 -> cta_tile_q=16.
    for kv_dtype in ("bfloat16", "float8_e4m3fn"):
        q_batched_short = _extend_query(
            kv_dtype=kv_dtype, batch_size=8, query_len=12, use_cuda_graph=True
        )
        assert {
            (c.extend_bf16_wide_tile, c.extend_fp8_pv_repack)
            for _, c in _tuning.TUNING.choices(q_batched_short, SM121_48)
        } == {(None, None)}
        q_batched_ok = _extend_query(
            kv_dtype=kv_dtype, batch_size=8, query_len=13, use_cuda_graph=True
        )
        configs_ok = [c for _, c in _tuning.TUNING.choices(q_batched_ok, SM121_48)]
        if kv_dtype == "bfloat16":
            assert {c.extend_bf16_wide_tile for c in configs_ok} == {False, True}
        else:
            assert {c.extend_fp8_pv_repack for c in configs_ok} == {False, True}

    # Eager extend (use_cuda_graph=False): BF16 wide tile is ineligible, while FP8
    # uses avg_packed_qo_len = (total_q * g) // batch > 32.
    q_bf16_eager = _extend_query(
        kv_dtype="bfloat16", batch_size=1, query_len=2048, use_cuda_graph=False
    )
    cfg_bf16_eager = _tuning.TUNING.default_config(q_bf16_eager, SM121_48)
    assert cfg_bf16_eager.extend_bf16_wide_tile is None
    assert {
        c.extend_bf16_wide_tile
        for _, c in _tuning.TUNING.choices(q_bf16_eager, SM121_48)
    } == {None}
    with pytest.raises(ValueError, match="extend_bf16_wide_tile"):
        _tuning.TUNING.validate_config(
            q_bf16_eager,
            replace(cfg_bf16_eager, extend_bf16_wide_tile=True),
            SM121_48,
        )

    q_fp8_eager_short = _extend_query(
        kv_dtype="float8_e4m3fn", batch_size=8, query_len=40, use_cuda_graph=False
    )
    assert {
        c.extend_fp8_pv_repack
        for _, c in _tuning.TUNING.choices(q_fp8_eager_short, SM121_48)
    } == {None}
    q_fp8_eager_ok = _extend_query(
        kv_dtype="float8_e4m3fn", batch_size=8, query_len=48, use_cuda_graph=False
    )
    assert {
        c.extend_fp8_pv_repack
        for _, c in _tuning.TUNING.choices(q_fp8_eager_ok, SM121_48)
    } == {False, True}

    # Non-SM12x future compute capability (e.g. (13, 0)) keeps both extend knobs None.
    future_dev = DeviceIdentity("nvidia", (13, 0), 128, "Future SM130")
    q_bf16 = _extend_query(kv_dtype="bfloat16", batch_size=1, query_len=2048)
    cfg_future = _tuning.TUNING.default_config(q_bf16, future_dev)
    assert cfg_future.extend_bf16_wide_tile is None
    with pytest.raises(ValueError, match="extend_bf16_wide_tile"):
        _tuning.TUNING.validate_config(
            q_bf16, replace(cfg_future, extend_bf16_wide_tile=True), future_dev
        )


@pytest.mark.cpu_only
def test_effort_off_defaults_match_runtime_heuristics_on_batched_and_unaligned_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)

    # 1. Batched FP8 num_qo_tiles boundary: batch=16, q_heads=32, kv_heads=4 (g=8),
    # 48 SMs (2 CTAs/SM -> 16-wave cutoff = 1536 CTAs = 384 qo_tiles * 4 kv_heads).
    # total_q=2960 -> ceil(2960*8/64) + 15 = 385 qo_tiles -> active_ctas=1540 > 1536 -> False.
    # total_q=2952 -> ceil(2952*8/64) + 15 = 384 qo_tiles -> active_ctas=1536 <= 1536 -> True.
    for total_q, expected_repack in ((2960, False), (2952, True)):
        q_fp8 = _extend_query(
            kv_dtype="float8_e4m3fn",
            q_heads=32,
            kv_heads=4,
            batch_size=16,
            query_len=total_q,
            cache_tokens=4096,
            autotune_effort="off",
        )
        cfg = _tuning.TUNING.default_config(q_fp8, SM121_48)
        assert cfg.extend_fp8_pv_repack is expected_repack
        num_qo_tiles = planner._extend_num_qo_tiles(
            total_q=total_q,
            batch=16,
            gqa_group_size=8,
            cta_tile_q=64,
            enable_cuda_graph=True,
        )
        assert (
            use_paged_extend_fp8_pv_repack(
                _fp8_extend_plan(num_qo_tiles=num_qo_tiles, num_kv_heads=4),
                resident_ctas_per_sm=2,
                num_sms=48,
            )
            is expected_repack
        )

    # 2. Non-page-aligned cache_tokens boundary on 48-SM SM121 BF16 extend:
    # total_q=4096, cache_tokens=13249, page_size=64 -> page-aligned kv_chunk_size=13312
    # -> average_visible_kv=11264 -> narrow_loop_iters=704 >= 704 -> True (N32).
    # cache_tokens=13248 -> kv_chunk_size=13248 -> average_visible_kv=11200 -> 700 < 704 -> False (N16).
    for cache_tokens, aligned_chunk, expected_wide in (
        (13249, 13312, True),
        (13248, 13248, False),
    ):
        q_bf16 = _extend_query(
            kv_dtype="bfloat16",
            batch_size=1,
            query_len=4096,
            cache_tokens=cache_tokens,
            page_size=64,
            autotune_effort="off",
        )
        cfg = _tuning.TUNING.default_config(q_bf16, SM121_48)
        assert cfg.extend_bf16_wide_tile is expected_wide
        plan = _bf16_extend_plan(total_q=4096, kv_chunk_size=aligned_chunk)
        assert (
            select_paged_forward_traits_from_plan(plan).cta_tile_kv == 32
        ) is expected_wide


@pytest.mark.cpu_only
@pytest.mark.parametrize("active_sms", [40, 32])
def test_get_active_sm_count_wired_in_planner_traits_and_merge(
    monkeypatch: pytest.MonkeyPatch,
    active_sms: int,
) -> None:
    # Provide physical 188-SM properties while monkeypatching get_active_sm_count
    # to 40/32 SMs so any regression back to physical multi_processor_count fails.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            multi_processor_count=188,
            shared_memory_per_multiprocessor=102400,
            shared_memory_per_block_optin=101376,
        ),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(planner, "get_active_sm_count", lambda _dev: active_sms)
    monkeypatch.setattr(traits, "get_active_sm_count", lambda _dev: active_sms)
    monkeypatch.setattr(merge, "get_active_sm_count", lambda _dev: active_sms)

    device = torch.device("cuda", 0)

    # use_paged_extend_fp8_pv_repack wave cutoff scales with active SMs.
    cutoff_tiles = (16 * active_sms * 2) // 4
    assert use_paged_extend_fp8_pv_repack(
        _fp8_extend_plan(num_qo_tiles=cutoff_tiles),
        resident_ctas_per_sm=2,
    )
    assert not use_paged_extend_fp8_pv_repack(
        _fp8_extend_plan(num_qo_tiles=cutoff_tiles + 1),
        resident_ctas_per_sm=2,
    )

    # _graph_max_batch_size_if_split uses active SMs.
    assert (
        _graph_max_batch_size_if_split(
            device=device, num_kv_heads=4, graph_ctas_per_sm=2
        )
        == (active_sms * 2) // 4
    )

    # _h256_gqa8_decode_chunk_budget scales from the 48-SM reference.
    expected_gqa8 = (19 * active_sms + 24) // 48
    assert (
        _h256_gqa8_decode_chunk_budget(
            device=device,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            num_q_heads=8,
            num_kv_heads=1,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=64,
            batch=1,
            max_effective_kv_pages=256,
            window_left=-1,
        )
        == expected_gqa8
    )

    # _h256_one_wave_decode_chunk_budget uses active SMs.
    assert (
        _h256_one_wave_decode_chunk_budget(
            device=device,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=64,
            batch=1,
            num_kv_heads=4,
            query_tiles_per_request=1,
            window_left=-1,
        )
        == active_sms // 4
    )

    # select_paged_forward_traits_from_plan selects N16 under 40/32 active SMs
    # (physical 188 SMs would select N32).
    medium_bf16 = _bf16_extend_plan(total_q=512, kv_chunk_size=1024)
    assert select_paged_forward_traits_from_plan(medium_bf16).cta_tile_kv == 16

    # default_paged_persistent_ctas sizes persistent CTAs from active SMs.
    assert (
        merge.default_paged_persistent_ctas(total_rows=64, num_heads=24, device=device)
        == active_sms * 3
    )


@pytest.mark.cpu_only
def test_limit_active_sm_count_propagates_to_planner_traits_and_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            multi_processor_count=48,
            shared_memory_per_multiprocessor=102400,
            shared_memory_per_block_optin=101376,
        ),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    device = torch.device("cuda", 0)

    # Uncapped 48 SMs: cutoff = 384 qo_tiles, merge CTAs = 144.
    assert use_paged_extend_fp8_pv_repack(
        _fp8_extend_plan(num_qo_tiles=300), resident_ctas_per_sm=2
    )
    assert (
        merge.default_paged_persistent_ctas(total_rows=64, num_heads=24, device=device)
        == 144
    )

    # Capped to 32 SMs (Green Context partition): cutoff drops to 256, merge CTAs = 96.
    with limit_active_sm_count(32, device=0):
        assert not use_paged_extend_fp8_pv_repack(
            _fp8_extend_plan(num_qo_tiles=300), resident_ctas_per_sm=2
        )
        assert (
            _graph_max_batch_size_if_split(
                device=device, num_kv_heads=4, graph_ctas_per_sm=2
            )
            == 16
        )
        assert (
            merge.default_paged_persistent_ctas(
                total_rows=64, num_heads=24, device=device
            )
            == 96
        )


def _run_extend_cuda_graph_parity(
    *,
    device: torch.device,
    kv_dtype: torch.dtype,
    override_field: str,
    override_value: bool,
) -> object:
    q_heads, kv_heads = 24, 4
    head_dim = 256
    page_size = 64
    batch_size = 1
    max_total_q = 256
    max_pages = 16
    pool_pages = 20

    torch.manual_seed(1234)
    q = (
        torch.randn(
            (max_total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    k_bf16 = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    v_bf16 = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    if kv_dtype == torch.float8_e4m3fn:
        k_cache = k_bf16.to(torch.float8_e4m3fn)
        v_cache = v_bf16.to(torch.float8_e4m3fn)
        k_descale = torch.ones((kv_heads,), dtype=torch.float32, device=device)
        v_descale = torch.ones((kv_heads,), dtype=torch.float32, device=device)
    else:
        k_cache = k_bf16
        v_cache = v_bf16
        k_descale = None
        v_descale = None

    table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
    lengths = torch.tensor([512], dtype=torch.int32, device=device)
    cu = torch.tensor([0, max_total_q], dtype=torch.int32, device=device)
    out = torch.full(
        (max_total_q, q_heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )

    caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=batch_size,
        max_page_table_width=max_pages,
        num_cache_pages=pool_pages,
        max_work_items=128,
        max_partial_rows=0,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    args = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        output=out,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    inv = dict(
        paged.invocation_from_tensors(caps, **args),
        window_left=-1,
        query_len=max_total_q,
    )
    base_plan = paged.plan(caps, invocation=inv)
    detected = detect_device(device)
    default_cfg = _tuning.TUNING.default_config(base_plan.query, detected.identity)
    override_cfg = replace(default_cfg, **{override_field: override_value})
    plan = paged.plan(caps, invocation=inv, override=override_cfg)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare(state):
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            binding = state.bind(scratch=scratch, **args, window_left=-1)
            return PreparedCall(
                run=lambda: state.run(binding),
                owners=(scratch, binding),
            )

        session.prepare(
            (plan.request(name=f"extend.{override_field}", prepare_call=prepare),)
        )
        state = require_prepared(plan, "attention.gqa", device)
        assert getattr(state.config, override_field) is override_value
        launcher = next(iter(state.programs.values()))
        if override_field == "extend_bf16_wide_tile":
            assert launcher.traits.cta_tile_kv == (32 if override_value else 16)
        else:
            assert launcher.forward_kernel.use_qwen_fp8_pv_repack is override_value

        session.freeze()
        (spec,) = plan.scratch_specs()
        shared_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        warmup_binding = paged.bind(
            plan, scratch=shared_scratch, **args, window_left=-1
        )
        out.fill_(float("nan"))
        paged.run(binding=warmup_binding)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                binding = paged.bind(
                    plan, scratch=shared_scratch, **args, window_left=-1
                )
                paged.run(binding=binding)
            torch.cuda.synchronize()

            ref_k = k_cache.float() if kv_dtype == torch.float8_e4m3fn else k_cache
            ref_v = v_cache.float() if kv_dtype == torch.float8_e4m3fn else v_cache

            for live_q, live_kv in ((256, 512), (128, 768), (64, 256)):
                cu.copy_(torch.tensor([0, live_q], dtype=torch.int32, device=device))
                lengths.copy_(torch.tensor([live_kv], dtype=torch.int32, device=device))
                out.fill_(float("nan"))
                shared_scratch.fill_(0x5A)
                graph.replay()
                torch.cuda.synchronize()

                assert torch.isfinite(out[:live_q]).all()
                ref_out = paged_attention_reference(
                    q[:live_q],
                    ref_k,
                    ref_v,
                    table,
                    lengths,
                    cu,
                    causal=True,
                    window_left=-1,
                )[0]
                max_diff = (out[:live_q].float() - ref_out.float()).abs().max().item()
                tol = 5e-3 if kv_dtype == torch.float8_e4m3fn else 2e-3
                assert max_diff <= tol, (
                    f"{override_field}={override_value} live=({live_q}, {live_kv}) "
                    f"max_diff={max_diff} > {tol}"
                )
        finally:
            graph.reset()
        from b12x._lib.compile_plan import program_keys

        return program_keys(launcher.forward)


def test_cuda_extend_bf16_wide_tile_parity_and_cuda_graph() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    key_false = _run_extend_cuda_graph_parity(
        device=device,
        kv_dtype=torch.bfloat16,
        override_field="extend_bf16_wide_tile",
        override_value=False,
    )
    key_true = _run_extend_cuda_graph_parity(
        device=device,
        kv_dtype=torch.bfloat16,
        override_field="extend_bf16_wide_tile",
        override_value=True,
    )
    assert key_false != key_true


def test_cuda_extend_fp8_pv_repack_parity_and_cuda_graph() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    key_false = _run_extend_cuda_graph_parity(
        device=device,
        kv_dtype=torch.float8_e4m3fn,
        override_field="extend_fp8_pv_repack",
        override_value=False,
    )
    key_true = _run_extend_cuda_graph_parity(
        device=device,
        kv_dtype=torch.float8_e4m3fn,
        override_field="extend_fp8_pv_repack",
        override_value=True,
    )
    assert key_false != key_true


@pytest.mark.parametrize(
    ("kv_dtype", "knob_field"),
    [
        (torch.bfloat16, "extend_bf16_wide_tile"),
        (torch.float8_e4m3fn, "extend_fp8_pv_repack"),
    ],
)
def test_cuda_extend_autotune_session_races_knob_and_matches_reference(
    tmp_path,
    kv_dtype: torch.dtype,
    knob_field: str,
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    q_heads, kv_heads = 24, 4
    head_dim = 256
    page_size = 64
    batch_size = 1
    max_total_q = 256
    max_pages = 16
    pool_pages = 20

    torch.manual_seed(2026)
    q = (
        torch.randn(
            (max_total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    k_bf16 = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    v_bf16 = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    if kv_dtype == torch.float8_e4m3fn:
        k_cache = k_bf16.to(torch.float8_e4m3fn)
        v_cache = v_bf16.to(torch.float8_e4m3fn)
        k_descale = torch.ones((kv_heads,), dtype=torch.float32, device=device)
        v_descale = torch.ones((kv_heads,), dtype=torch.float32, device=device)
    else:
        k_cache = k_bf16
        v_cache = v_bf16
        k_descale = None
        v_descale = None

    table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
    lengths = torch.tensor([512], dtype=torch.int32, device=device)
    cu = torch.tensor([0, max_total_q], dtype=torch.int32, device=device)
    out = torch.full(
        (max_total_q, q_heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )

    caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=batch_size,
        max_page_table_width=max_pages,
        num_cache_pages=pool_pages,
        max_work_items=128,
        max_partial_rows=0,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    args = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        output=out,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    inv = dict(
        paged.invocation_from_tensors(caps, **args),
        window_left=-1,
        query_len=max_total_q,
        graph_ctas_per_sm=2,
    )
    plan = paged.plan(caps, invocation=inv)
    detected = detect_device(device)
    choices = [cfg for _, cfg in _tuning.TUNING.choices(plan.query, detected.identity)]
    assert {getattr(cfg, knob_field) for cfg in choices} == {False, True}

    seen_values: set[bool] = set()
    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as session:

        def prepare(state):
            seen_values.add(getattr(state.config, knob_field))
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            q_tmp = q.clone()
            out_tmp = torch.empty_like(out)
            local_args = dict(args, q=q_tmp, output=out_tmp)
            binding = state.bind(scratch=scratch, **local_args, window_left=-1)
            return PreparedCall(
                run=lambda b=binding: state.run(b),
                output=out_tmp,
                produce=lambda dst=q_tmp: dst.copy_(q),
                owners=(q_tmp, out_tmp, binding, *scratch),
            )

        session.prepare(
            (
                plan.request(
                    name=f"extend.autotune.{knob_field}",
                    prepare_call=prepare,
                    benchmark_call=prepare,
                ),
            )
        )
        assert seen_values == {False, True}
        state = require_prepared(plan, "attention.gqa", device)
        selected = getattr(state.config, knob_field)
        assert isinstance(selected, bool)

        spec = plan.scratch_specs()[0]
        shared_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = paged.bind(plan, scratch=[shared_scratch], **args, window_left=-1)
        out.fill_(float("nan"))
        paged.run(binding=binding)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()

        ref_k = k_cache.float() if kv_dtype == torch.float8_e4m3fn else k_cache
        ref_v = v_cache.float() if kv_dtype == torch.float8_e4m3fn else v_cache
        ref_out = paged_attention_reference(
            q, ref_k, ref_v, table, lengths, cu, causal=True, window_left=-1
        )[0]
        max_diff = (out.float() - ref_out.float()).abs().max().item()
        tol = 5e-3 if kv_dtype == torch.float8_e4m3fn else 2e-3
        assert max_diff <= tol
