"""Arithmetic constraints select legal MLA candidates without pinning kernel plans."""

from dataclasses import asdict, replace
from contextlib import nullcontext
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import compressed_sparse_mla as mla
from b12x.attention.compressed_sparse_mla._preparation import _caps
from b12x.attention.compressed_sparse_mla._tuning import (
    _FUSED_MXFP8_WO_QUERY_FIELDS,
    SparseMlaQuery,
    TUNING,
)
from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation.session import PreparationJob, _declaration_key


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "SM120")


def declaration(*, heads=16, mode="decode", indexed=False, arithmetic=None):
    q = torch.empty((3, heads, 512), dtype=torch.bfloat16)
    cache = torch.empty((2, 64 * 528), dtype=torch.uint8)
    options = {} if arithmetic is None else {"compute_mode": arithmetic}
    caps = mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=3,
        max_width=256 if indexed else 128,
        swa_width=128,
        indexed_width=128 if indexed else 0,
        cache_format="deepseek_v41",
        mode=mode,
        **options,
    )
    return mla.plan(
        caps,
        invocation=mla.invocation_from_tensors(
            q=q,
            swa_k_cache=cache,
            indexed_k_cache=cache if indexed else None,
            out=torch.empty_like(q),
        ),
    )


@pytest.mark.parametrize("heads", [1, 8, 16, 24, 32])
@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
@pytest.mark.parametrize("indexed", [False, True])
def test_bf16_restricts_arithmetic_and_retains_other_tuning_domains(
    heads, mode, indexed
):
    auto = declaration(heads=heads, mode=mode, indexed=indexed)
    constrained = declaration(
        heads=heads, mode=mode, indexed=indexed, arithmetic="bf16"
    )
    assert auto.override is None and constrained.override is None
    auto_configuration = auto.contract.configure(auto.query, device=DEVICE)
    configuration = constrained.contract.configure(constrained.query, device=DEVICE)
    auto_choices = auto.contract.eligible_plan(auto.query, DEVICE).candidates
    choices = constrained.contract.eligible_plan(constrained.query, DEVICE).candidates
    assert {config for _, config in choices} == {
        config for _, config in auto_choices if config.v41_compute_mode == "bf16"
    }
    assert choices and configuration.default in {config for _, config in choices}
    assert configuration.default.v41_compute_mode == "bf16"
    assert configuration.default.v41_heads_per_block == 16
    auto_domains = {knob.name: knob.values for knob in auto_configuration.space.knobs}
    domains = {knob.name: knob.values for knob in configuration.space.knobs}
    assert domains.pop("v41_compute_mode") == ("bf16",)
    assert auto_domains.pop("v41_compute_mode") == ("fp8", "bf16")
    assert domains == auto_domains
    encoded = constrained.contract.encode_query(constrained.query)
    assert constrained.contract.query_schema_version == 30
    assert "compute_mode" in constrained.contract.query_fields
    assert "v41_compute_mode" not in encoded
    assert encoded["compute_mode"] == "bf16"
    assert SparseMlaQuery(**encoded) == constrained.query
    assert _declaration_key(auto) != _declaration_key(constrained)
    restored = _caps(constrained.query, configuration.default, 0)
    assert restored.compute_mode == "bf16"
    assert restored.kv_dtype == torch.uint8
    for field in (
        "kv_dtype",
        "swa_page_size",
        "indexed_page_size",
        "swa_cache_shape",
        "indexed_cache_shape",
    ):
        assert getattr(constrained.query, field) == getattr(auto.query, field)


@pytest.mark.parametrize("heads", [1, 8, 16, 24, 32])
@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
def test_auto_retains_default_candidates_and_query_cache_identity(heads, mode):
    implicit = declaration(heads=heads, mode=mode)
    explicit = declaration(heads=heads, mode=mode, arithmetic="auto")
    assert implicit.contract is TUNING and explicit.contract is TUNING
    assert TUNING.query_schema_version == 29
    legacy_payload = asdict(implicit.query)
    for field_name in (
        "compute_mode",
        "q_angles_present",
        "swa_history_present",
        "kv_ready_before_pdl",
        "mxfp8_inv_rope_heads_per_group",
        *_FUSED_MXFP8_WO_QUERY_FIELDS,
    ):
        del legacy_payload[field_name]
    assert implicit.contract.encode_query(implicit.query) == legacy_payload
    legacy = replace(implicit, query=SparseMlaQuery(**legacy_payload))
    assert _declaration_key(implicit) == _declaration_key(legacy)
    assert implicit.contract.encode_query(
        implicit.query
    ) == explicit.contract.encode_query(explicit.query)
    defaults = [
        plan.contract.configure(plan.query, device=DEVICE).default
        for plan in (implicit, explicit)
    ]
    assert defaults[0] == defaults[1]
    assert defaults[0].v41_compute_mode == "bf16"
    assert defaults[0].v41_heads_per_block == 16
    configs = [
        config for _, config in TUNING.eligible_plan(implicit.query, DEVICE).candidates
    ]
    split_configs = [config for config in configs if not config.single_pass]
    single_pass_configs = [config for config in configs if config.single_pass]
    if mode != "decode":
        assert not split_configs
        assert {
            (config.v41_compute_mode, config.v41_heads_per_block)
            for config in single_pass_configs
        } == {("bf16", 16), ("fp8", 16)}
    else:
        expected_split = {("bf16", 16), ("fp8", 8)}
        if heads % 16 == 0:
            expected_split.add(("fp8", 16))
        assert {
            (config.v41_compute_mode, config.v41_heads_per_block)
            for config in split_configs
        } == expected_split
        expected_sp = {("bf16", 16), ("fp8", 16)} if heads % 8 == 0 else set()
        assert {
            (config.v41_compute_mode, config.v41_heads_per_block)
            for config in single_pass_configs
        } == expected_sp


@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
def test_bf16_rejects_direct_or_cached_fp8_configuration(mode):
    constrained = declaration(mode=mode, arithmetic="bf16")
    contract = constrained.contract
    configuration = contract.configure(constrained.query, device=DEVICE)
    fp8 = replace(configuration.default, v41_compute_mode="fp8")
    assignment = FrozenMapping(asdict(fp8))
    with pytest.raises(ValueError, match="arithmetic constraint"):
        contract.configure(constrained.query, device=DEVICE, override=fp8)
    with pytest.raises(ValueError, match="arithmetic constraint"):
        contract.validate_config(constrained.query, fp8, DEVICE)
    with pytest.raises(ValueError):
        configuration.space.validate(assignment)
    with pytest.raises(ValueError):
        contract.lower(constrained.query, DEVICE, assignment)
    # Cached assignments also pass through lowering after parameter-space validation.
    with pytest.raises(ValueError, match="arithmetic constraint"):
        contract._lower(constrained.query, DEVICE, assignment)


def test_compile_payload_rejects_fp8_before_lowering(monkeypatch):
    from b12x.attention.compressed_sparse_mla import _preparation

    constrained = declaration(arithmetic="bf16")
    fp8 = replace(
        TUNING.default_config(constrained.query, DEVICE), v41_compute_mode="fp8"
    )
    monkeypatch.setattr(
        _preparation,
        "_lower_launch",
        lambda *_: pytest.fail("invalid config reached lowering"),
    )
    compile_payload = inspect.unwrap(_preparation.compile_compressed_sparse_mla)
    with pytest.raises(ValueError, match="arithmetic constraint"):
        compile_payload(constrained.query.to_dict(), asdict(fp8), 0)


@pytest.mark.parametrize("arithmetic", ["fp8", "float32", None, 1])
def test_caps_rejects_unsupported_arithmetic_constraints(arithmetic):
    with pytest.raises(ValueError, match="'auto' or 'bf16'"):
        mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=3,
            max_width=128,
            cache_format="deepseek_v41",
            compute_mode=arithmetic,
        )


def test_bf16_constraint_requires_mixed_v41_cache_format():
    with pytest.raises(ValueError, match="requires cache_format='deepseek_v41'"):
        mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=3,
            max_width=128,
            cache_format="deepseek_v4",
            compute_mode="bf16",
        )


def test_sm12x_v41_auto_defaults_to_bf16_and_preserves_other_targets_and_v4():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    b300 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
    b200 = DeviceIdentity("nvidia", (10, 0), 148, "NVIDIA B200")
    ada = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA RTX 4090")

    for mode in ("decode", "extend", "verify", "draft_extend"):
        for heads in (8, 16, 24, 32, 64, 128):
            plan = declaration(heads=heads, mode=mode, arithmetic="auto")
            q = plan.query
            for sm12x_dev in (DEVICE, gb10):
                cfg = TUNING.default_config(q, sm12x_dev)
                assert cfg.v41_compute_mode == "bf16"
                assert cfg.v41_heads_per_block == 16
                TUNING.validate_config(q, cfg, sm12x_dev)
                off_set, def_set, audit_set = (
                    {
                        c
                        for _, c in TUNING.choices(
                            replace(q, autotune_effort=e), sm12x_dev
                        )
                    }
                    for e in ("off", q.autotune_effort, "audit")
                )
                assert off_set == {cfg}
                assert cfg in def_set
                assert def_set <= audit_set

            for other in (b300, b200, ada, None):
                cfg_other = TUNING.default_config(q, other)
                assert cfg_other.v41_compute_mode == "fp8"
                assert cfg_other.v41_heads_per_block == (
                    8 if mode == "decode" and heads % 16 else 16
                )

    # deepseek_v4 must retain v41_compute_mode="fp8" on both SM120 and SM121.
    v4_query = replace(
        declaration(heads=64, mode="decode", arithmetic="auto").query,
        cache_format="deepseek_v4",
        kv_dtype="float8_e4m3fn",
    )
    for sm12x_dev in (DEVICE, gb10):
        cfg_v4 = TUNING.default_config(v4_query, sm12x_dev)
        assert cfg_v4.v41_compute_mode == "fp8"
        assert cfg_v4.v41_heads_per_block == 16
        TUNING.validate_config(v4_query, cfg_v4, sm12x_dev)


def test_decode_split_swa_and_q_angles_plumbing():
    from types import SimpleNamespace

    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
        invocation_from_descriptors,
    )

    caps = mla.Caps(
        device="cpu",
        num_q_heads=24,
        max_q_rows=8,
        max_width=640,
        swa_width=128,
        indexed_width=512,
        swa_page_size=64,
        indexed_page_size=64,
        cache_format="deepseek_v41",
        mode="decode",
        compute_mode="bf16",
    )
    inv = invocation_from_descriptors(
        q=FrozenMapping(
            {
                "shape": (8, 24, 512),
                "stride": (24 * 512, 512, 1),
                "alignment": 16,
                "dtype": "bfloat16",
            }
        ),
        swa_cache=FrozenMapping(
            {
                "shape": (16, 64 * 528),
                "stride": (64 * 528, 1),
                "alignment": 16,
                "dtype": "uint8",
            }
        ),
        indexed_cache=FrozenMapping(
            {
                "shape": (16, 64 * 288),
                "stride": (64 * 288, 1),
                "alignment": 16,
                "dtype": "uint8",
            }
        ),
        q_angles_present=True,
        swa_history_present=True,
    )
    assert inv["q_angles_present"] is True
    assert inv["swa_history_present"] is True

    p = mla.plan(caps, invocation=inv)
    assert p.query.q_angles_present is True
    assert p.query.swa_history_present is True
    encoded = p.contract.encode_query(p.query)
    assert encoded["swa_history_present"] is True
    assert encoded["q_angles_present"] is True
    assert SparseMlaQuery(**encoded) == p.query

    cfg = p.contract.configure(p.query, device=DEVICE).default
    assert cfg.v41_compute_mode == "bf16"
    assert not cfg.single_pass
    # Auto compute_mode with swa_history_present=True still locks BF16 H24 decode.
    caps_auto = replace(caps, compute_mode="auto")
    p_auto = mla.plan(caps_auto, invocation=inv)
    auto_modes = {
        c.v41_compute_mode for _, c in p_auto.contract.choices(p_auto.query, DEVICE)
    }
    assert auto_modes == {"bf16"}

    # Non-decode, non-24-head, or non-H24-eligible decode queries reject swa_history_present=True.
    with pytest.raises(ValueError, match="mode='decode'"):
        mla.plan(replace(caps, mode="extend"), invocation=inv)
    with pytest.raises(ValueError, match="24 local Q heads"):
        inv32 = invocation_from_descriptors(
            q=FrozenMapping(
                {
                    "shape": (8, 32, 512),
                    "stride": (32 * 512, 512, 1),
                    "alignment": 16,
                    "dtype": "bfloat16",
                }
            ),
            swa_cache=inv["swa_k_cache"],
            indexed_cache=inv["indexed_k_cache"],
            swa_history_present=True,
        )
        mla.plan(replace(caps, num_q_heads=32), invocation=inv32)
    with pytest.raises(ValueError, match="swa_width > 0"):
        mla.plan(replace(caps, swa_width=0, max_width=512), invocation=inv)
    with pytest.raises(ValueError, match="q_stride\\[-1\\] == 1"):
        inv_strided = invocation_from_descriptors(
            q=FrozenMapping(
                {
                    "shape": (8, 24, 512),
                    "stride": (24 * 512 * 2, 512 * 2, 2),
                    "alignment": 16,
                    "dtype": "bfloat16",
                }
            ),
            swa_cache=inv["swa_k_cache"],
            indexed_cache=inv["indexed_k_cache"],
            swa_history_present=True,
        )
        mla.plan(caps, invocation=inv_strided)
    with pytest.raises(ValueError, match="qk_head_dim == 512"):
        TUNING.validate_query(replace(p.query, qk_head_dim=256), None)

    # Direct config validation rejects single_pass or fp8 when swa_history_present=True.
    with pytest.raises(ValueError, match="multi-split BF16 H24 decode"):
        TUNING.validate_config(
            p_auto.query, replace(cfg, v41_compute_mode="fp8"), DEVICE
        )
    with pytest.raises(
        ValueError,
        match="config path does not match|multi-split BF16 H24 decode",
    ):
        TUNING.validate_config(p_auto.query, replace(cfg, single_pass=True), DEVICE)

    # _lower_launch fails closed if prepare_unified_decode_launch does not select h24_split_swa,
    # and compile_compressed_sparse_mla validates config even when compute_mode == "auto".
    import inspect

    from b12x.attention.compressed_sparse_mla import _preparation as mla_prep

    lower_src = inspect.getsource(mla_prep._lower_launch)
    assert "if query.swa_history_present and not launch.h24_split_swa:" in lower_src
    compile_src = inspect.getsource(mla_prep.compile_compressed_sparse_mla.__wrapped__)
    assert (
        'if query.compute_mode != "auto" or query.swa_history_present:' in compile_src
    )

    # _PreparedCompressedSparseMla.uses_swa_history & run() guard missing/unexpected history.
    import torch

    stub_binding = SimpleNamespace(
        q=torch.empty((8, 24, 512), dtype=torch.bfloat16),
        q_angles=None,
    )
    stub_q_angles = torch.empty((8, 64), dtype=torch.float32)

    prepared_on = _PreparedCompressedSparseMla(
        query=p.query,
        config=cfg,
        scratch_plan=None,
        launch=SimpleNamespace(h24_q_rope=True, h24_split_swa=True),
        mapper=None,
    )
    assert prepared_on.uses_q_angles is True
    assert prepared_on.uses_swa_history is True
    with pytest.raises(ValueError, match="requires swa_history and swa_history_rows"):
        prepared_on.run(
            stub_binding,
            swa_k_cache=None,
            indexed_k_cache=object(),
            q_angles=stub_q_angles,
        )

    p_no_hist = mla.plan(
        caps,
        invocation=invocation_from_descriptors(
            q=inv["q"],
            swa_cache=inv["swa_k_cache"],
            indexed_cache=inv["indexed_k_cache"],
            q_angles_present=True,
            swa_history_present=False,
        ),
    )
    prepared_off = _PreparedCompressedSparseMla(
        query=p_no_hist.query,
        config=cfg,
        scratch_plan=None,
        launch=SimpleNamespace(h24_q_rope=True, h24_split_swa=False),
        mapper=None,
    )
    assert prepared_off.uses_swa_history is False
    with pytest.raises(ValueError, match="swa_history_present=True"):
        prepared_off.run(
            stub_binding,
            swa_k_cache=None,
            indexed_k_cache=object(),
            q_angles=stub_q_angles,
            swa_history=object(),
            swa_history_rows=object(),
        )


def test_h24_kv_ready_before_pdl_opt_in_and_fail_closed(monkeypatch):
    """Verify pure-SWA H24 kv_ready_before_pdl plumbing, cache omission, and fail-closed guards."""
    import inspect
    import torch

    from b12x.attention._shared.mla.kernel import prepare_unified_decode_launch
    from b12x.attention.compressed_sparse_mla import _preparation as mla_prep
    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
        invocation_from_descriptors,
    )

    caps_pure_swa = mla.Caps(
        device="cpu",
        num_q_heads=24,
        max_q_rows=8,
        max_width=512,
        swa_width=512,
        indexed_width=0,
        swa_page_size=64,
        indexed_page_size=0,
        cache_format="deepseek_v41",
        mode="decode",
        compute_mode="bf16",
    )
    inv_pure_swa = invocation_from_descriptors(
        q=FrozenMapping(
            {
                "shape": (8, 24, 512),
                "stride": (24 * 512, 512, 1),
                "alignment": 16,
                "dtype": "bfloat16",
            }
        ),
        swa_cache=FrozenMapping(
            {
                "shape": (16, 64 * 528),
                "stride": (64 * 528, 1),
                "alignment": 16,
                "dtype": "uint8",
            }
        ),
        indexed_cache=None,
        q_angles_present=True,
        swa_history_present=True,
        kv_ready_before_pdl=True,
    )
    assert inv_pure_swa["kv_ready_before_pdl"] is True

    p_on = mla.plan(caps_pure_swa, invocation=inv_pure_swa)
    assert p_on.query.kv_ready_before_pdl is True
    encoded_on = p_on.contract.encode_query(p_on.query)
    assert encoded_on["kv_ready_before_pdl"] is True
    assert SparseMlaQuery(**encoded_on) == p_on.query

    # Default False is omitted from encoded query payload for full cache-key invariance.
    inv_default = invocation_from_descriptors(
        q=inv_pure_swa["q"],
        swa_cache=inv_pure_swa["swa_k_cache"],
        indexed_cache=None,
        q_angles_present=True,
        swa_history_present=True,
    )
    assert "kv_ready_before_pdl" not in inv_default
    p_default = mla.plan(caps_pure_swa, invocation=inv_default)
    assert p_default.query.kv_ready_before_pdl is False
    assert "kv_ready_before_pdl" not in p_default.contract.encode_query(p_default.query)

    # Reject kv_ready_before_pdl=True when swa_history_present=False or indexed_cache_present=True.
    with pytest.raises(ValueError, match="swa_history_present=True"):
        mla.plan(
            caps_pure_swa,
            invocation=invocation_from_descriptors(
                q=inv_pure_swa["q"],
                swa_cache=inv_pure_swa["swa_k_cache"],
                indexed_cache=None,
                swa_history_present=False,
                kv_ready_before_pdl=True,
            ),
        )
    caps_hybrid = replace(
        caps_pure_swa, indexed_width=512, indexed_page_size=64, max_width=1024
    )
    with pytest.raises(ValueError, match="pure-SWA decode"):
        mla.plan(
            caps_hybrid,
            invocation=invocation_from_descriptors(
                q=inv_pure_swa["q"],
                swa_cache=inv_pure_swa["swa_k_cache"],
                indexed_cache=FrozenMapping(
                    {
                        "shape": (16, 64 * 288),
                        "stride": (64 * 288, 1),
                        "alignment": 16,
                        "dtype": "uint8",
                    }
                ),
                swa_history_present=True,
                kv_ready_before_pdl=True,
            ),
        )
    with pytest.raises(TypeError, match="kv_ready_before_pdl must be a boolean"):
        TUNING.validate_query(replace(p_on.query, kv_ready_before_pdl=1), None)

    # prepare_unified_decode_launch enables h24_kv_ready_before_pdl ONLY for pure-SWA H24 split-SWA.
    from b12x.attention._shared.mla import h24_decode
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    monkeypatch.setattr(h24_decode, "is_h24_decode_eligible", lambda **_kw: True)

    q_stub = torch.empty((8, 24, 512), dtype=torch.bfloat16)
    swa_cache_stub = torch.empty((16, 64 * 528), dtype=torch.uint8)
    swa_idx_stub = torch.empty((8, 512), dtype=torch.int32)
    idx_cache_stub = torch.empty((16, 64 * 288), dtype=torch.uint8)
    idx_idx_stub = torch.empty((8, 512), dtype=torch.int32)
    ws_stub = SimpleNamespace(max_chunks_per_row=64)
    traits_stub = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    launch_ok = prepare_unified_decode_launch(
        q_all=q_stub,
        swa_k_cache=swa_cache_stub,
        swa_indices=swa_idx_stub,
        workspace=ws_stub,
        swa_page_size=64,
        sm_count=188,
        v41_compute_mode="bf16",
        traits_override=traits_stub,
        split_swa_present=True,
        kv_ready_before_pdl=True,
    )
    assert launch_ok.h24_kv_ready_before_pdl is True
    launch_extra = prepare_unified_decode_launch(
        q_all=q_stub,
        swa_k_cache=swa_cache_stub,
        swa_indices=swa_idx_stub,
        workspace=ws_stub,
        swa_page_size=64,
        sm_count=188,
        indexed_k_cache=idx_cache_stub,
        indexed_indices=idx_idx_stub,
        indexed_page_size=64,
        v41_compute_mode="bf16",
        traits_override=traits_stub,
        split_swa_present=True,
        kv_ready_before_pdl=True,
    )
    assert launch_extra.h24_kv_ready_before_pdl is False
    launch_no_split = prepare_unified_decode_launch(
        q_all=q_stub,
        swa_k_cache=swa_cache_stub,
        swa_indices=swa_idx_stub,
        workspace=ws_stub,
        swa_page_size=64,
        sm_count=188,
        v41_compute_mode="bf16",
        traits_override=traits_stub,
        split_swa_present=False,
        kv_ready_before_pdl=True,
    )
    assert launch_no_split.h24_kv_ready_before_pdl is False

    # _lower_launch fails closed when h24_kv_ready_before_pdl is not selected.
    lower_src = inspect.getsource(mla_prep._lower_launch)
    assert (
        "if query.kv_ready_before_pdl and not launch.h24_kv_ready_before_pdl:"
        in lower_src
    )

    # _PreparedCompressedSparseMla.run() fails closed if caller omits kv_ready_before_pdl=True.
    cfg = p_on.contract.configure(p_on.query, device=DEVICE).default
    prepared = _PreparedCompressedSparseMla(
        query=p_on.query,
        config=cfg,
        scratch_plan=None,
        launch=SimpleNamespace(
            h24_q_rope=True, h24_split_swa=True, h24_kv_ready_before_pdl=True
        ),
        mapper=None,
    )
    assert prepared.uses_kv_ready_before_pdl is True
    stub_binding = SimpleNamespace(
        q=torch.empty((8, 24, 512), dtype=torch.bfloat16),
        q_angles=None,
    )
    with pytest.raises(ValueError, match="kv_ready_before_pdl=True at run time"):
        prepared.run(
            stub_binding,
            swa_k_cache=object(),
            indexed_k_cache=None,
            q_angles=torch.empty((8, 64), dtype=torch.float32),
            swa_history=object(),
            swa_history_rows=object(),
            kv_ready_before_pdl=False,
        )

    # Bidirectional fail-closed: plan prepared with kv_ready_before_pdl=False rejects True at run time.
    prepared_off = _PreparedCompressedSparseMla(
        query=p_default.query,
        config=cfg,
        scratch_plan=None,
        launch=SimpleNamespace(
            h24_q_rope=True, h24_split_swa=True, h24_kv_ready_before_pdl=False
        ),
        mapper=None,
    )
    assert prepared_off.uses_kv_ready_before_pdl is False
    with pytest.raises(
        ValueError, match="requires a plan declared with kv_ready_before_pdl=True"
    ):
        prepared_off.run(
            stub_binding,
            swa_k_cache=object(),
            indexed_k_cache=None,
            q_angles=torch.empty((8, 64), dtype=torch.float32),
            swa_history=object(),
            swa_history_rows=object(),
            kv_ready_before_pdl=True,
        )

    # Symmetric fail-closed in kernel.run_unified_decode (both directions):
    import b12x.attention._shared.mla.kernel as mla_kernel

    q_run = torch.zeros((8, 24, 512), dtype=torch.bfloat16)
    swa_k_run = torch.zeros((16, 64 * 528), dtype=torch.uint8)
    swa_idx_run = torch.zeros((8, 512), dtype=torch.int32)
    swa_len_run = torch.full((8,), 512, dtype=torch.int32)
    hist_run = torch.zeros((4, 128 * 528), dtype=torch.uint8)
    hist_rows_run = torch.arange(4, dtype=torch.int64)
    ws_run = SimpleNamespace(
        max_chunks_per_row=64,
        num_chunks_value=64,
        tmp_output=torch.zeros((8, 24, 64, 512), dtype=torch.bfloat16),
        tmp_lse=torch.zeros((8, 24, 64), dtype=torch.float32),
        output_buffer=torch.zeros((8, 24, 512), dtype=torch.bfloat16),
        final_lse=torch.zeros((8, 24), dtype=torch.float32),
        num_chunks_ptr=torch.full((1,), 64, dtype=torch.int32),
    )
    for prep_flag, call_flag in ((True, False), (False, True)):
        prep_launch = replace(
            launch_ok,
            h24_q_rope=False,
            h24_split_swa=True,
            h24_kv_ready_before_pdl=prep_flag,
        )
        with pytest.raises(
            ValueError,
            match="runtime unified decode metadata differs from its prepared launch",
        ):
            mla_kernel.run_unified_decode(
                q_all=q_run,
                swa_k_cache=swa_k_run,
                swa_indices=swa_idx_run,
                swa_topk_lengths=swa_len_run,
                workspace=ws_run,
                sm_scale=512**-0.5,
                swa_page_size=64,
                swa_history=hist_run,
                swa_history_rows=hist_rows_run,
                kv_ready_before_pdl=call_flag,
                prepared=prep_launch,
            )

    # Positive end-to-end forwarding on CPU:
    # _PreparedCompressedSparseMla.run(..., kv_ready_before_pdl=True) ->
    # compressed_sparse_mla_decode_forward -> run_unified_decode -> launch_h24_decode.
    import b12x.attention._shared.mla.compressed_api as capi_mod
    import b12x.attention._shared.mla.h24_decode as h24_mod

    seen_h24_kwargs: list[dict[str, object]] = []

    def fake_launch_h24_decode(*args, **kwargs):
        seen_h24_kwargs.append(dict(kwargs))
        return True

    monkeypatch.setattr(h24_mod, "launch_h24_decode", fake_launch_h24_decode)
    monkeypatch.setattr(capi_mod, "_use_sm120_sparse_mla", lambda **_kw: True)
    prep_launch_pos = replace(
        launch_ok,
        h24_q_rope=False,
        h24_split_swa=True,
        h24_kv_ready_before_pdl=True,
        h24_fused_merge=True,
        grid_programs=(SimpleNamespace(split_angles=True),),
    )
    prepared_pos = _PreparedCompressedSparseMla(
        query=replace(p_on.query, q_angles_present=False),
        config=cfg,
        scratch_plan=None,
        launch=prep_launch_pos,
        mapper=None,
    )
    pos_binding = SimpleNamespace(
        scratch=SimpleNamespace(
            mode="decode",
            use_cuda_graph=False,
            max_total_q=8,
            max_batch=8,
            max_q_rows=8,
            num_q_heads=24,
            head_dim=512,
            v_head_dim=512,
            topk=512,
            max_width=512,
            swa_width=512,
            indexed_width=0,
            swa_page_size=64,
            indexed_page_size=0,
            max_chunks_per_row=64,
            num_chunks_value=64,
            tmp_output=ws_run.tmp_output,
            tmp_lse=ws_run.tmp_lse,
            output_buffer=ws_run.output_buffer,
            final_lse=ws_run.final_lse,
            num_chunks_ptr=ws_run.num_chunks_ptr,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            cache_format="deepseek_v41",
            compute_mode="bf16",
            fused_mxfp8_wo=False,
            output_mode="internal",
            device=torch.device("cpu"),
            execution_config=SimpleNamespace(
                v41_compute_mode="bf16",
                v41_heads_per_block=8,
            ),
        ),
        q=q_run,
        swa_indices=swa_idx_run,
        swa_lengths=swa_len_run,
        indexed_indices=None,
        indexed_lengths=None,
        indexed_page_table=None,
        indexed_request_ids=None,
        q_angles=None,
    )
    prepared_pos.run(
        pos_binding,
        swa_k_cache=swa_k_run,
        indexed_k_cache=None,
        sm_scale=512**-0.5,
        swa_page_size=64,
        swa_history=hist_run,
        swa_history_rows=hist_rows_run,
        kv_ready_before_pdl=True,
    )
    assert len(seen_h24_kwargs) == 1
    assert seen_h24_kwargs[0]["kv_ready_before_pdl"] is True
