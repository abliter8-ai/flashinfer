"""CPU regression tests for EXL3 roofline compilation and active-SM clamping."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from b12x._lib.utils import device as device_utils
from b12x.moe._shared.kernels import exl3_roofline_launch as erl


def _stub_compile_env(monkeypatch, *, cuda_initialized: bool, active_sms: int = 188):
    lut_calls: list[torch.device] = []
    sentinel_lut = torch.empty((1,), dtype=torch.uint8)

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(erl, "get_active_sm_count", lambda _device, **_kw: active_sms)
    monkeypatch.setattr(erl, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        erl,
        "b12x_compile",
        lambda *args, **kwargs: ("compiled", kwargs.get("compile_spec")),
    )
    monkeypatch.setattr(
        erl,
        "compile_w4a16_route_pack_launches",
        lambda **kwargs: ("route_pack", kwargs["tokens"], kwargs["block_size"]),
    )

    def fake_lut(device):
        lut_calls.append(device)
        return sentinel_lut

    monkeypatch.setattr(erl, "lut_e4m3_direct_table", fake_lut)
    return lut_calls, sentinel_lut


def test_compile_exl3_roofline_skips_direct_lut_when_cuda_uninitialized(monkeypatch):
    lut_calls, _ = _stub_compile_env(monkeypatch, cuda_initialized=False)
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=8,
        hidden_size=512,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="w2a16",
        device=torch.device("cuda", 0),
    )
    assert lut_calls == []
    assert launches.direct_lut is None


def test_compile_exl3_roofline_materializes_direct_lut_when_cuda_initialized(
    monkeypatch,
):
    lut_calls, sentinel_lut = _stub_compile_env(monkeypatch, cuda_initialized=True)
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=8,
        hidden_size=512,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="w2a16",
        device=torch.device("cuda", 0),
    )
    assert lut_calls == [torch.device("cuda", 0)]
    assert launches.direct_lut is sentinel_lut


def test_compile_exl3_roofline_respects_active_sm_count_limit(monkeypatch):
    _stub_compile_env(monkeypatch, cuda_initialized=False)
    # Restore real get_active_sm_count with stubbed physical SM count so
    # limit_active_sm_count is exercised end-to-end without CUDA hardware.
    monkeypatch.setattr(erl, "get_active_sm_count", device_utils.get_active_sm_count)
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, **_kw: None
    )

    with device_utils.limit_active_sm_count(40, device=0):
        launches = erl.compile_exl3_roofline_launches(
            capacity_tokens=8,
            hidden_size=512,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            trellis_bits=2,
            prefill_mode="w2a16",
            device=torch.device("cuda", 0),
        )
    assert launches.sms == 40


def _make_fake_cuda_tensor(shape, dtype):
    backing = torch.zeros(shape, dtype=dtype)

    class _FakeCudaTensor:
        def __init__(self, t):
            self._t = t
            self.shape = t.shape
            self.dtype = t.dtype
            self.device = torch.device("cuda", 0)

        def __getitem__(self, item):
            return _FakeCudaTensor(self._t[item])

        def view(self, *args):
            return _FakeCudaTensor(self._t.view(*args))

        def reshape(self, *args):
            return _FakeCudaTensor(self._t.reshape(*args))

        def zero_(self):
            return self

    return _FakeCudaTensor(backing)


def test_launch_exl3_roofline_clamps_runtime_sms_and_split_k(monkeypatch):
    recorded: dict[str, tuple] = {}

    def _rec(name):
        def _fn(*args):
            recorded[name] = args

        return _fn

    H, I, E, K = 512, 256, 8, 8
    # base_ctas = K * (I // 128) = 16; k128_tiles = H // 128 = 4.
    # At 48 SMs: split_k = min(4, 48 // 16) = 3.
    # Clamped to 40 SMs: split_k = min(4, 40 // 16) = 2.
    rpl = SimpleNamespace(max_packed_routes=1024, max_route_blocks=64)
    launches = SimpleNamespace(
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=K,
        sms=48,
        prefill_mode="mxfp8",
        c_in_fp16=_rec("in_fp16"),
        c_in_mxfp8=_rec("in_mxfp8"),
        c_out_bf16=_rec("out_bf16"),
        c_out_f32=_rec("out_f32"),
        c_out_f32_bf16=_rec("out_f32_bf16"),
        c_out_f32_f32=_rec("out_f32_f32"),
        c_dec_fc1_m1=_rec("dec_fc1_m1"),
        c_dec_fc1_fused=_rec("dec_fc1_fused"),
        c_dec_act=_rec("dec_act"),
        c_dec_fc2_m1=_rec("dec_fc2_m1"),
        c_dec_fc2_pk=_rec("dec_fc2_pk"),
        c_pre_fc1=_rec("pre_fc1"),
        c_pre_fc2=_rec("pre_fc2"),
        c_mx_fc1=_rec("mx_fc1"),
        c_mx_fc2=_rec("mx_fc2"),
        select_route_pack=lambda _m, _bs: rpl,
    )
    buffers = SimpleNamespace(
        y_rot_bf16=_make_fake_cuda_tensor((513, H), torch.bfloat16),
        x_rot_f16=_make_fake_cuda_tensor((513, H), torch.float16),
        a_scales=_make_fake_cuda_tensor((513, H // 32), torch.uint8),
        fc1_accum_f32=_make_fake_cuda_tensor((4096,), torch.float32),
        w13_u32=_make_fake_cuda_tensor((16,), torch.uint32),
        w2_u32=_make_fake_cuda_tensor((16,), torch.uint32),
        intermediate_u32=_make_fake_cuda_tensor((16,), torch.uint32),
        block_expert_ids=_make_fake_cuda_tensor((64,), torch.int32),
        packed_route_indices=_make_fake_cuda_tensor((1024,), torch.int32),
        packed_route_count=_make_fake_cuda_tensor((1,), torch.int32),
        expert_offsets=_make_fake_cuda_tensor((E + 1,), torch.int32),
        expert_counts=_make_fake_cuda_tensor((E,), torch.int32),
        direct_lut=_make_fake_cuda_tensor((16,), torch.uint8),
        rot_f16=_make_fake_cuda_tensor((16,), torch.float16),
        rot_u16=_make_fake_cuda_tensor((16,), torch.uint16),
        packed_rot=0,
        sign_patterns=_make_fake_cuda_tensor((E,), torch.uint8),
        sign_table=_make_fake_cuda_tensor((16,), torch.float16),
        gate_suh=_make_fake_cuda_tensor((H,), torch.float16),
        down_svh=_make_fake_cuda_tensor((H,), torch.float16),
    )

    monkeypatch.setattr(erl, "current_cuda_stream", lambda: 1234)
    monkeypatch.setattr(erl, "pack_topk_routes_by_expert", lambda *a, **kw: None)
    seen_calls: list[tuple[torch.device, object]] = []

    def _fake_active_sms(dev, *, stream=None):
        seen_calls.append((dev, stream))
        return 40

    monkeypatch.setattr(erl, "get_active_sm_count", _fake_active_sms)

    # 1. M=1 decode: split_k and grid_ctas both reflect clamped 40 SMs.
    erl.run_exl3_roofline_moe(
        a=_make_fake_cuda_tensor((1, H), torch.bfloat16),
        topk_ids=_make_fake_cuda_tensor((1, K), torch.int32),
        topk_weights=_make_fake_cuda_tensor((1, K), torch.float32),
        output=_make_fake_cuda_tensor((1, H), torch.bfloat16),
        launches=launches,
        buffers=buffers,
    )
    assert seen_calls[-1] == (torch.device("cuda", 0), 1234)
    # c_dec_fc1_m1 trailing args: (..., split_k, packed_rot, sms, stream)
    assert recorded["dec_fc1_m1"][-4] == 2
    assert recorded["dec_fc1_m1"][-2] == 40
    assert recorded["dec_fc2_m1"][-2] == 40

    # 2. M=8 decode: packed decode FC1/FC2 receive clamped 40 SMs.
    erl.run_exl3_roofline_moe(
        a=_make_fake_cuda_tensor((8, H), torch.bfloat16),
        topk_ids=_make_fake_cuda_tensor((8, K), torch.int32),
        topk_weights=_make_fake_cuda_tensor((8, K), torch.float32),
        output=_make_fake_cuda_tensor((8, H), torch.bfloat16),
        launches=launches,
        buffers=buffers,
    )
    assert recorded["dec_fc1_fused"][-2] == 40
    assert recorded["dec_fc2_pk"][-2] == 40

    # 3. M=64 W2A16 prefill: FC1/FC2 receive clamped 40 SMs.
    erl.run_exl3_roofline_moe(
        a=_make_fake_cuda_tensor((64, H), torch.bfloat16),
        topk_ids=_make_fake_cuda_tensor((64, K), torch.int32),
        topk_weights=_make_fake_cuda_tensor((64, K), torch.float32),
        output=_make_fake_cuda_tensor((64, H), torch.bfloat16),
        launches=launches,
        buffers=buffers,
    )
    assert recorded["pre_fc1"][-2] == 40
    assert recorded["pre_fc2"][-2] == 40

    # 4. M=513 MXFP8 prefill: FC1/FC2 receive clamped 40 SMs.
    erl.run_exl3_roofline_moe(
        a=_make_fake_cuda_tensor((513, H), torch.bfloat16),
        topk_ids=_make_fake_cuda_tensor((513, K), torch.int32),
        topk_weights=_make_fake_cuda_tensor((513, K), torch.float32),
        output=_make_fake_cuda_tensor((513, H), torch.bfloat16),
        launches=launches,
        buffers=buffers,
    )
    assert recorded["mx_fc1"][-2] == 40
    assert recorded["mx_fc2"][-2] == 40
