"""Numerical/layout oracles for native V4.1 vision support operations."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from b12x.norm import vision
from ..conftest import require_b12x


def _plan(device, operation, channels, *, heads=1, ratio=1):
    query = vision.VisionQuery(
        operation=operation, channels=channels, heads=heads, ratio=ratio
    )
    return vision.plan(query, device=device)


def test_vision_query_validates_types_and_rope_head_dim():
    gelu = vision.VisionQuery(operation="gelu", channels=128, heads=1, ratio=2)
    for field in ("channels", "heads", "ratio"):
        for value in (True, 1.0, 0, -1):
            with pytest.raises(ValueError, match="positive integers"):
                replace(gelu, **{field: value})
    with pytest.raises(ValueError, match="only rope"):
        replace(gelu, heads=2)

    rope = vision.VisionQuery(operation="rope", channels=8, heads=2, ratio=2)
    for channels, heads in ((6, 1), (6, 4), (4, 2)):
        with pytest.raises(ValueError, match="multiple of four"):
            replace(rope, channels=channels, heads=heads)


def test_run_state_validates_empty_channels_int32_rows_and_odd_dummy_pointers(
    monkeypatch,
):
    query = vision.VisionQuery(operation="gelu", channels=128, heads=1, ratio=1)
    state = vision.VisionState(query, object(), vision._POINTER_TYPES)
    launches = []
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(vision, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(vision, "run_compiled", lambda _, args: launches.append(args))

    x = torch.empty(129, dtype=torch.bfloat16)[1:].view(1, 128)
    assert x.data_ptr() % 4 == 2
    empty = x[:0]
    assert vision._run_state(state, empty, empty, 0) is empty
    with pytest.raises(ValueError, match="channel geometry"):
        vision._run_state(state, empty[:, :64], empty[:, :64], 0)
    with pytest.raises(ValueError, match="rows must fit in int32"):
        vision._run_state(state, x, x, 2**31)
    assert not launches

    out = torch.empty_like(x)
    vision._run_state(state, x, out, 1)
    (args,) = launches
    assert tuple(p._pointer for p in args[:6]) == (
        x.data_ptr(),
        out.data_ptr(),
        16,
        16,
        16,
        16,
    )


def test_overlap_uses_live_byte_ranges():
    x = torch.empty(8, dtype=torch.bfloat16)
    tail = x[4:].view(torch.int32)
    assert not vision._overlaps(x, 8, tail, tail.nbytes)
    assert vision._overlaps(x, 10, tail, tail.nbytes)
    assert vision._overlaps(tail, tail.nbytes, x, 10)
    assert not vision._overlaps(x, x.nbytes, tail, 0)


def _check_merge_dimensions(x, out, plan):
    for bad in (True, 1.0, 0, -1):
        for h, w, ratio in ((bad, 1, 1), (1, bad, 1), (1, 1, bad)):
            with pytest.raises(ValueError, match="positive integer"):
                vision.run_spatial_merge(x, h, w, ratio=ratio, out=out, plan=plan)
    with pytest.raises(ValueError, match="dimensions must fit in int32"):
        vision.run_spatial_merge(x, 2**31 - 1, 1, ratio=2, out=out, plan=plan)


def _check_rope_dimensions(args):
    for bad in (True, 1.0, 0, -1):
        for field in ("height", "width"):
            with pytest.raises(ValueError, match="invalid image dimensions"):
                vision.run_rope_qkv(**(args | {field: bad}))
    with pytest.raises(ValueError, match="rows must fit in int32"):
        vision.run_rope_qkv(**(args | {"height": 2**16, "width": 2**15}))


def test_merge_and_rope_reject_bool_and_int32_overflow_dimensions(monkeypatch):
    monkeypatch.setattr(vision, "_check", lambda x, out: None)
    x = torch.empty(1, 24, dtype=torch.bfloat16)
    _check_merge_dimensions(x, torch.empty_like(x), None)
    q, k, v = torch.empty(3, 1, 1, 8, dtype=torch.bfloat16)
    args = dict(
        qkv=x,
        height=1,
        width=1,
        inv_freq=torch.ones(2, dtype=torch.float32),
        q=q,
        k=k,
        v=v,
        cu_seqlens=torch.empty(2, dtype=torch.int32),
        plan=None,
    )
    _check_rope_dimensions(args)
    for field, dtype in (("inv_freq", torch.float32), ("cu_seqlens", torch.int32)):
        misaligned = torch.frombuffer(bytearray(10), dtype=dtype, offset=2)
        with pytest.raises(ValueError, match="4-byte aligned"):
            vision.run_rope_qkv(**(args | {field: misaligned}))


def test_gelu_exact_inplace_odd_offset_and_partial_overlap():
    device = require_b12x()
    plan = _plan(device, "gelu", 128)
    buf = torch.linspace(-3, 3, 513, device=device).bfloat16()
    x = buf[1:].view(4, 128)
    out = torch.empty_like(buf)[1:].view_as(x)
    assert x.data_ptr() % 4 == out.data_ptr() % 4 == 2
    expected = F.gelu(x, approximate="none")
    for dst in (out, x):
        vision.run_gelu(x, out=dst, plan=plan)
        torch.testing.assert_close(dst, expected, atol=2e-5, rtol=0.008)

    buf.fill_(-1)
    with pytest.raises(ValueError, match="not partially"):
        vision.run_gelu(buf[:-1].view_as(x), out=x, plan=plan)
    assert (buf == -1).all()

    empty = x[:0]
    assert vision.run_gelu(empty, out=empty, plan=plan) is empty
    with pytest.raises(ValueError, match="channel geometry"):
        vision.run_gelu(empty, out=empty, plan=_plan(device, "gelu", 64))


def test_spatial_merge_odd_offset_and_overlap_guards():
    device = require_b12x()
    plan = _plan(device, "merge", 5, ratio=2)
    buf = torch.arange(21, device=device, dtype=torch.bfloat16)
    x = buf[1:].view(4, 5)
    out = torch.empty_like(buf)[1:].view(1, 20)
    assert x.data_ptr() % 4 == out.data_ptr() % 4 == 2
    image = x.T.reshape(1, 5, 2, 2).float()
    expected = F.unfold(image, 2, stride=2)[0].T.bfloat16()
    vision.run_spatial_merge(x, 2, 2, ratio=2, out=out, plan=plan)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)

    before = buf.clone()
    with pytest.raises(ValueError, match="must not overlap"):
        vision.run_spatial_merge(
            x, 2, 2, ratio=1, out=x, plan=_plan(device, "merge", 5)
        )
    with pytest.raises(ValueError, match="must not overlap"):
        vision.run_spatial_merge(x, 2, 2, ratio=2, out=buf[:-1].view_as(out), plan=plan)
    assert torch.equal(buf, before)
    _check_merge_dimensions(x, out, plan)


def _rope_reference(qkv, height, width, inv, heads):
    rows = height * width
    pos_h = torch.arange(height, device=qkv.device)[:, None].expand(height, width)
    pos_w = torch.arange(width, device=qkv.device)[None, :].expand(height, width)
    angles = (
        torch.stack((pos_h, pos_w), -1).reshape(rows, 2, 1).float() * inv
    ).flatten(1)[:, None]
    cosine, sine = angles.cos(), angles.sin()

    def rotate(source):
        first, second = source.float().chunk(2, -1)
        return torch.cat(
            (first * cosine - second * sine, second * cosine + first * sine), -1
        ).bfloat16()

    q, k, v = qkv.view(rows, 3, heads, -1).unbind(1)
    return rotate(q), rotate(k), v


def test_rope_qkv_overlap_and_tail_contracts():
    device = require_b12x()
    height, width, heads, dim = 2, 2, 2, 8
    rows = height * width
    capacity = 2 * rows
    qkv = torch.arange(rows * 3 * heads * dim, device=device).view(rows, -1)
    qkv = (qkv % 7 - 3).bfloat16()
    inv = torch.tensor([1.0, 0.25], dtype=torch.float32, device=device)
    cu = torch.full((2,), -1, dtype=torch.int32, device=device)
    storage = torch.full(
        (capacity + rows, heads, dim), -7, dtype=torch.bfloat16, device=device
    )
    q = storage[:capacity]
    k, v = torch.full_like(q, -8), torch.full_like(q, -9)
    args = dict(
        qkv=qkv,
        height=height,
        width=width,
        inv_freq=inv,
        q=q,
        k=k,
        v=v,
        cu_seqlens=cu,
        plan=_plan(device, "rope", heads * dim, heads=heads),
    )
    _check_rope_dimensions(args)
    buffers = (storage, k, v, cu, qkv, inv)
    before = [t.clone() for t in buffers]
    for overlap in (
        {"k": storage[1 : capacity + 1]},
        {"v": qkv.flatten()[1 : 1 + v.numel()].view_as(v)},
        {"cu_seqlens": q[0, 0, 2:6].view(torch.int32)},
        {"cu_seqlens": qkv[0, 2:6].view(torch.int32)},
        {"cu_seqlens": inv.view(torch.int32)},
        {"inv_freq": k[0, 0, 2:6].view(torch.float32)},
    ):
        with pytest.raises(ValueError, match="must not overlap"):
            vision.run_rope_qkv(**(args | overlap))
    for tensor, original in zip(buffers, before, strict=True):
        assert torch.equal(tensor.view(torch.uint8), original.view(torch.uint8))

    shared_inv = qkv[0, :4].view(torch.float32)
    shared_inv.copy_(inv)
    # The first K prefix starts at the first unused Q row. The second pair shares only reads.
    for dst_k, freq in ((storage[rows:], inv), (k, shared_inv)):
        q.fill_(-7)
        dst_k.fill_(-8)
        v.fill_(-9)
        cu.fill_(-1)
        expected_q, expected_k, expected_v = _rope_reference(
            qkv, height, width, freq, heads
        )
        vision.run_rope_qkv(**(args | {"k": dst_k, "inv_freq": freq}))
        torch.testing.assert_close(q[:rows], expected_q, atol=0.008, rtol=0.008)
        torch.testing.assert_close(dst_k[:rows], expected_k, atol=0.008, rtol=0.008)
        torch.testing.assert_close(v[:rows], expected_v, atol=0, rtol=0)
        assert cu.tolist() == [0, rows]
        if dst_k is k:
            assert (q[rows:] == -7).all()
        assert (dst_k[rows:] == -8).all()
        assert (v[rows:] == -9).all()


def test_rectangular_rope_and_live_capacity_isolation():
    device = require_b12x()
    from b12x.attention import varlen
    from b12x._lib.runtime_control import kernel_resolution_guard

    torch.manual_seed(414)
    capacity, heads, dim = 128, 2, 64
    q, k, v = [
        torch.empty(capacity, heads, dim, device=device, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    inv = 1.0 / (
        10000.0
        ** (
            torch.arange(0, dim // 2, 2, device=device, dtype=torch.float32)
            / (dim // 2)
        )
    )
    cu = torch.zeros(2, dtype=torch.int32, device=device)
    sp = varlen.plan(
        q, k, v, cu, cu, max_seqlen_q=capacity, max_seqlen_k=capacity, causal=False
    )
    (spec,) = sp.memory_requirements().scratch
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    binding = varlen.bind(
        sp,
        scratch=scratch,
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=capacity,
        max_seqlen_k=capacity,
        causal=False,
    )
    rope_plan = _plan(device, "rope", heads * dim, heads=heads)
    for iteration, (height, width) in enumerate(((7, 11), (3, 5), (5, 3))):
        rows = height * width
        qkv = torch.randn(rows, 3 * heads * dim, device=device, dtype=torch.bfloat16)
        # Poison capacity tails so accidental attention to a different image
        # cannot be hidden by benign zeros or nearly identical values.
        q.fill_(float("nan"))
        k.fill_(float("nan"))
        v.fill_(float("nan"))
        guard = (
            kernel_resolution_guard("vision live image sizes reuse planned attention")
            if iteration
            else nullcontext()
        )
        with guard:
            vision.run_rope_qkv(
                qkv,
                height,
                width,
                inv,
                q=q,
                k=k,
                v=v,
                cu_seqlens=cu,
                plan=rope_plan,
            )
            actual, _ = varlen.run(binding=binding)
        torch.testing.assert_close(
            cu, torch.tensor([0, rows], device=device, dtype=torch.int32)
        )
        expected_q, expected_k, expected_v = _rope_reference(
            qkv, height, width, inv, heads
        )
        torch.testing.assert_close(q[:rows], expected_q, atol=0.008, rtol=0.008)
        torch.testing.assert_close(k[:rows], expected_k, atol=0.008, rtol=0.008)
        torch.testing.assert_close(v[:rows], expected_v, atol=0, rtol=0)
        scores = (
            torch.einsum("thd,shd->hts", expected_q.float(), expected_k.float())
            * dim**-0.5
        )
        oracle = torch.einsum(
            "hts,shd->thd", scores.softmax(-1), expected_v.float()
        ).bfloat16()
        torch.testing.assert_close(actual[:rows], oracle, atol=0.016, rtol=0.02)


@pytest.mark.parametrize("height,width", [(4, 7), (1, 5)])
def test_channel_major_unfold_with_odd_padding(height, width):
    device = require_b12x()

    channels, ratio = 5, 3
    x = (
        torch.arange(height * width * channels, device=device)
        .reshape(-1, channels)
        .bfloat16()
    )
    out = torch.empty(
        ((height + 2) // 3 * ((width + 2) // 3), channels * 9),
        device=device,
        dtype=torch.bfloat16,
    )
    merge_plan = _plan(device, "merge", channels, ratio=ratio)
    vision.run_spatial_merge(x, height, width, ratio=ratio, out=out, plan=merge_plan)
    image = x.reshape(height, width, channels).permute(2, 0, 1)
    padded = F.pad(image, (0, -width % ratio, 0, -height % ratio))
    oracle = F.unfold(padded[None].float(), ratio, stride=ratio)[0].T.bfloat16()
    torch.testing.assert_close(out, oracle, atol=0, rtol=0)


def test_default_gelu_not_tanh_and_graph_replay():
    device = require_b12x()

    x = torch.linspace(-5, 5, 4096, device=device).bfloat16().reshape(16, 256)
    out = torch.empty_like(x)
    gelu_plan = _plan(device, "gelu", x.shape[1])
    vision.run_gelu(x, out=out, plan=gelu_plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        vision.run_gelu(x, out=out, plan=gelu_plan)
    x.neg_()
    graph.replay()
    oracle = F.gelu(x, approximate="none")
    torch.testing.assert_close(out, oracle, atol=2e-5, rtol=0.008)
    # Around the negative tail, tanh-GELU differs by orders of this tolerance.
    negative = (x < -3) & (x > -4)
    torch.testing.assert_close(out[negative], oracle[negative], atol=2e-6, rtol=0.01)
