# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime unit and SM120 GPU tests for b12x cooperative launch SM guards."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as b12x_device
from b12x._lib.utils.device import (
    capture_kernel_sm_scope,
    require_min_compute_sms,
    scale_min_compute_sms,
    track_capture_min_compute_sms,
)


class _FakeCudaTensor:
    """CPU-backed tensor proxy reporting a CUDA device for CPU-only CI unit tests."""

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        device: torch.device = torch.device("cuda", 0),
    ) -> None:
        self._tensor = tensor
        self.device = device

    @property
    def dtype(self) -> torch.dtype:
        return self._tensor.dtype

    @property
    def shape(self) -> torch.Size:
        return self._tensor.shape

    @property
    def ndim(self) -> int:
        return self._tensor.ndim

    @property
    def is_meta(self) -> bool:
        return False

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def is_contiguous(self) -> bool:
        return self._tensor.is_contiguous()

    def numel(self) -> int:
        return self._tensor.numel()

    def element_size(self) -> int:
        return self._tensor.element_size()

    def data_ptr(self) -> int:
        return self._tensor.data_ptr()

    def stride(self, dim: int | None = None):
        return self._tensor.stride() if dim is None else self._tensor.stride(dim)

    def __getitem__(self, item):
        return _FakeCudaTensor(self._tensor[item], device=self.device)

    def view(self, *shape):
        return _FakeCudaTensor(self._tensor.view(*shape), device=self.device)

    def reshape(self, *shape):
        return _FakeCudaTensor(self._tensor.reshape(*shape), device=self.device)

    def narrow(self, dim: int, start: int, length: int):
        return _FakeCudaTensor(
            self._tensor.narrow(dim, start, length), device=self.device
        )


def test_capture_kernel_sm_scope_enforces_reserve_sms_and_attributes_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """capture_kernel_sm_scope enforces live active_sms and attributes per-CUgraphNode bindings."""
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: 48)
    monkeypatch.setattr(
        b12x_device,
        "_query_capture_stream_state",
        lambda _s, *, device=None: (True, (0x100,), frozenset({0x100})),
    )
    monkeypatch.setattr(
        b12x_device,
        "_capture_new_kernel_nodes",
        lambda _s, _pre, **_kw: (True, [0x200]),
    )

    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            44,
            device=torch.device("cuda", 0),
            stream=1234,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            pass

    # Clampable floor is reserve_sms + max(1, min_compute_sms) = 5, NOT 44 or 48.
    assert box["min_compute_sms"] == 5
    assert box["kernel_launches"] == [
        {
            "node": 0x200,
            "policy": "clamp_largest_axis",
            "reserve_sms": 4,
            "min_compute_sms": 1,
        }
    ]

    # Live active_sms too small for required + reserve_sms fails closed before launch.
    with pytest.raises(ValueError, match="requires 49 co-resident SMs"):
        require_min_compute_sms(
            45,
            device=torch.device("cuda", 0),
            stream=1234,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        )


@pytest.mark.parametrize("cuda13_edge_tuple", [True, False])
def test_capture_new_kernel_nodes_walks_interior_dependencies_and_resolves_default_stream(
    monkeypatch: pytest.MonkeyPatch,
    cuda13_edge_tuple: bool,
) -> None:
    """Backward dependency traversal attributes interior cooperative nodes and resolves stream=None."""
    cuda_mod = b12x_device.cuda
    ok = cuda_mod.CUresult.CUDA_SUCCESS
    active = cuda_mod.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
    kernel_type = cuda_mod.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
    memset_type = cuda_mod.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET

    # Graph topology: pre(0x100) -> coop1(0x201) -> noncoop(0x202) -> coop2(0x203) -> noncoop2(0x204).
    parents: dict[int, list[int]] = {
        0x100: [],
        0x201: [0x100],
        0x202: [0x201],
        0x203: [0x202],
        0x204: [0x203],
        0x205: [],
    }
    node_types: dict[int, object] = {
        0x100: kernel_type,
        0x201: kernel_type,
        0x202: memset_type,
        0x203: kernel_type,
        0x204: kernel_type,
        0x205: kernel_type,
    }
    coop_flags: dict[int, int] = {
        0x100: 1,
        0x201: 1,
        0x202: 0,
        0x203: 1,
        0x204: 0,
        0x205: 1,
    }
    frontier_state: dict[str, object] = {"deps": [0x100], "graph_nodes": [0x100]}
    queried_streams: list[int] = []

    def _fake_capture_info(cu_stream):
        queried_streams.append(int(cu_stream))
        return (ok, active, 1, 0x999, frontier_state["deps"], [], 0)

    def _fake_get_nodes(_graph, count=0):
        all_nodes = list(frontier_state["graph_nodes"])
        if count == 0:
            return (ok, [], len(all_nodes))
        out = all_nodes[:count]
        return (ok, out, len(out))

    def _fake_get_deps(node, count=0):
        dep_list = parents.get(int(node), [])
        if count == 0:
            return (
                (ok, [], [], len(dep_list))
                if cuda13_edge_tuple
                else (ok, [], len(dep_list))
            )
        out = dep_list[:count]
        return (
            (ok, out, [None] * len(out), len(out))
            if cuda13_edge_tuple
            else (ok, out, len(out))
        )

    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        b12x_device.torch.cuda,
        "current_stream",
        lambda _dev=None: SimpleNamespace(cuda_stream=0xCAFE0000),
    )
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: 188)
    monkeypatch.setattr(cuda_mod, "cuCtxGetCurrent", lambda: (ok, 0x12340000))
    monkeypatch.setattr(cuda_mod, "cuStreamGetCaptureInfo", _fake_capture_info)
    monkeypatch.setattr(cuda_mod, "cuGraphGetNodes", _fake_get_nodes)
    monkeypatch.setattr(cuda_mod, "cuGraphNodeGetDependencies", _fake_get_deps)
    monkeypatch.setattr(
        cuda_mod, "cuGraphNodeGetType", lambda node: (ok, node_types[int(node)])
    )
    monkeypatch.setattr(
        cuda_mod,
        "cuGraphKernelNodeGetAttribute",
        lambda node, _attr: (ok, SimpleNamespace(cooperative=coop_flags[int(node)])),
    )

    # 1. Split-projection pattern: pre -> coop1 -> noncoop -> coop2 with stream=None.
    frontier_state["deps"] = [0x100]
    frontier_state["graph_nodes"] = [0x100]
    queried_streams.clear()
    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=None,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            frontier_state["deps"] = [0x203]
            frontier_state["graph_nodes"] = [0x100, 0x201, 0x202, 0x203]

    assert queried_streams == [0xCAFE0000, 0xCAFE0000]
    assert box["min_compute_sms"] == 5
    assert [rec["node"] for rec in box["kernel_launches"]] == [0x201, 0x203]

    # 2. Cooperative launch followed by a trailing non-cooperative epilogue:
    #    leaf frontier is noncoop2 (0x204), yet both interior coop nodes are captured.
    frontier_state["deps"] = [0x100]
    frontier_state["graph_nodes"] = [0x100]
    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=0xCAFE0000,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            frontier_state["deps"] = [0x204]
            frontier_state["graph_nodes"] = [0x100, 0x201, 0x202, 0x203, 0x204]

    assert [rec["node"] for rec in box["kernel_launches"]] == [0x201, 0x203]

    # 3a. Empty frontier returning None on a fresh empty graph attributes the new root node.
    frontier_state["deps"] = None
    frontier_state["graph_nodes"] = []
    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=0xCAFE0000,
            owner="W4A16FusedMoeKernel",
            reserve_sms=0,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            frontier_state["deps"] = [0x205]
            frontier_state["graph_nodes"] = [0x205]

    assert box["min_compute_sms"] == 1
    assert [rec["node"] for rec in box["kernel_launches"]] == [0x205]

    # 3b. Empty stream frontier on a graph that already has prior node 0x100 must NOT
    #     re-attribute prior node 0x100 when 0x201 depends on it.
    frontier_state["deps"] = None
    frontier_state["graph_nodes"] = [0x100]
    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=0xCAFE0000,
            owner="W4A16FusedMoeKernel",
            reserve_sms=0,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            frontier_state["deps"] = [0x201]
            frontier_state["graph_nodes"] = [0x100, 0x201]

    assert box["min_compute_sms"] == 1
    assert [rec["node"] for rec in box["kernel_launches"]] == [0x201]


def test_capture_kernel_sm_scope_allows_per_thread_stream_and_preserves_floor_on_inspection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CU_STREAM_PER_THREAD (handle 2) is queried and any inspection error preserves the full floor."""
    cuda_mod = b12x_device.cuda
    ok = cuda_mod.CUresult.CUDA_SUCCESS
    err_invalid = cuda_mod.CUresult.CUDA_ERROR_INVALID_VALUE
    active = cuda_mod.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
    kernel_type = cuda_mod.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
    per_thread_handle = int(getattr(cuda_mod, "CU_STREAM_PER_THREAD", 2))

    state: dict[str, object] = {
        "deps": [0x100],
        "graph_nodes": [0x100],
        "fail_mode": None,
        "post_call": 0,
        "coop": 1,
    }
    queried_streams: list[int] = []

    def _fake_capture_info(cu_stream):
        queried_streams.append(int(cu_stream))
        state["post_call"] = int(state["post_call"]) + 1
        if state["fail_mode"] == "post_capture_info" and int(state["post_call"]) == 2:
            return (err_invalid, active, 0, 0, [], [], 0)
        return (ok, active, 1, 0x999, state["deps"], [], 0)

    def _fake_get_nodes(_graph, count=0):
        if state["fail_mode"] == "graph_nodes":
            return (err_invalid, [], 0)
        nodes = list(state["graph_nodes"])
        if count == 0:
            return (ok, [], len(nodes))
        return (ok, nodes[:count], min(count, len(nodes)))

    def _fake_get_deps(node, count=0):
        if state["fail_mode"] == "node_deps":
            return (err_invalid, [], [], 0)
        dep_list = [0x100] if int(node) == 0x201 else []
        if count == 0:
            return (ok, [], [], len(dep_list))
        out = dep_list[:count]
        return (ok, out, [None] * len(out), len(out))

    def _fake_get_type(_node):
        if state["fail_mode"] == "node_type":
            return (err_invalid, kernel_type)
        return (ok, kernel_type)

    def _fake_get_attr(_node, _attr):
        if state["fail_mode"] == "node_attr":
            return (err_invalid, SimpleNamespace(cooperative=0))
        return (ok, SimpleNamespace(cooperative=int(state["coop"])))

    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: 188)
    monkeypatch.setattr(cuda_mod, "cuCtxGetCurrent", lambda: (ok, 0x12340000))
    monkeypatch.setattr(cuda_mod, "cuStreamGetCaptureInfo", _fake_capture_info)
    monkeypatch.setattr(cuda_mod, "cuGraphGetNodes", _fake_get_nodes)
    monkeypatch.setattr(cuda_mod, "cuGraphNodeGetDependencies", _fake_get_deps)
    monkeypatch.setattr(cuda_mod, "cuGraphNodeGetType", _fake_get_type)
    monkeypatch.setattr(cuda_mod, "cuGraphKernelNodeGetAttribute", _fake_get_attr)

    # 1. CU_STREAM_PER_THREAD (handle 2) is allowed through _can_query_capture_stream.
    assert (
        b12x_device._can_query_capture_stream(
            per_thread_handle, device=torch.device("cuda", 0)
        )
        == per_thread_handle
    )
    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            188,
            device=torch.device("cuda", 0),
            stream=per_thread_handle,
            owner="Prefill128x256SwiGLUQuantKernel (Stream-K)",
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            state["deps"] = [0x201]
            state["graph_nodes"] = [0x100, 0x201]

    assert queried_streams == [per_thread_handle, per_thread_handle]
    assert box["min_compute_sms"] == 1
    assert box["kernel_launches"] == [
        {
            "node": 0x201,
            "policy": "clamp_largest_axis",
            "reserve_sms": 0,
            "min_compute_sms": 1,
        }
    ]

    # 2. Failed inspection queries after a successful 188-CTA launch retain the full 188-SM floor
    #    rather than publishing min_compute_sms=1 with missing node handles.
    for fail_mode in (
        "node_deps",
        "node_attr",
        "node_type",
        "graph_nodes",
        "post_capture_info",
    ):
        state["fail_mode"] = fail_mode
        state["post_call"] = 0
        state["coop"] = 1
        state["deps"] = [0x100]
        state["graph_nodes"] = [0x100]
        with track_capture_min_compute_sms() as box:
            with capture_kernel_sm_scope(
                188,
                device=torch.device("cuda", 0),
                stream=per_thread_handle,
                owner="Prefill128x256SwiGLUQuantKernel (Stream-K)",
                cooperative_grid_policy="clamp_largest_axis",
                min_compute_sms=1,
            ):
                state["deps"] = [0x201]
                state["graph_nodes"] = [0x100, 0x201]
        assert box["min_compute_sms"] == 188, f"failed for {fail_mode}"
        assert box["kernel_launches"] == [], f"failed for {fail_mode}"

    # 3. Active capture yielding zero cooperative nodes for a clampable launch retains full floor.
    state["fail_mode"] = None
    state["post_call"] = 0
    state["coop"] = 0
    state["deps"] = [0x100]
    state["graph_nodes"] = [0x100]
    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=per_thread_handle,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            state["deps"] = [0x201]
            state["graph_nodes"] = [0x100, 0x201]
    assert box["min_compute_sms"] == 188
    assert box["kernel_launches"] == []


def test_capture_kernel_sm_scope_bounds_attribution_at_stream_joins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Joining another capture stream preserves B's policy, records C once, and rejects ambiguous joins."""
    cuda_mod = b12x_device.cuda
    ok = cuda_mod.CUresult.CUDA_SUCCESS
    active = cuda_mod.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
    kernel_type = cuda_mod.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL

    s1_handle = 0xCAFE1000
    s2_handle = 0xCAFE2000

    frontiers: dict[int, list[int]] = {}
    parents: dict[int, list[int]] = {}
    graph_nodes: list[int] = []

    def _fake_capture_info(cu_stream):
        return (ok, active, 1, 0x999, frontiers.get(int(cu_stream), []), [], 0)

    def _fake_get_nodes(_graph, count=0):
        if count == 0:
            return (ok, [], len(graph_nodes))
        out = graph_nodes[:count]
        return (ok, out, len(out))

    def _fake_get_deps(node, count=0):
        dep_list = parents.get(int(node), [])
        if count == 0:
            return (ok, [], [], len(dep_list))
        out = dep_list[:count]
        return (ok, out, [None] * len(out), len(out))

    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: 188)
    monkeypatch.setattr(cuda_mod, "cuCtxGetCurrent", lambda: (ok, 0x12340000))
    monkeypatch.setattr(cuda_mod, "cuStreamGetCaptureInfo", _fake_capture_info)
    monkeypatch.setattr(cuda_mod, "cuGraphGetNodes", _fake_get_nodes)
    monkeypatch.setattr(cuda_mod, "cuGraphNodeGetDependencies", _fake_get_deps)
    monkeypatch.setattr(cuda_mod, "cuGraphNodeGetType", lambda _n: (ok, kernel_type))
    monkeypatch.setattr(
        cuda_mod,
        "cuGraphKernelNodeGetAttribute",
        lambda _n, _a: (ok, SimpleNamespace(cooperative=1)),
    )

    # 1. Stream 2 runs cooperative B (0x300) under its own scope (reserve_sms=2) before
    #    stream 1 enters C's scope (reserve_sms=4), joins stream 2, and launches C (0x201).
    #    Node A (0x100) is stream 1's prior node.
    frontiers.clear()
    parents.clear()
    graph_nodes[:] = [0x100]
    frontiers[s1_handle] = [0x100]
    frontiers[s2_handle] = []
    parents[0x100] = []

    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            186,
            device=torch.device("cuda", 0),
            stream=s2_handle,
            owner="Stream2KernelB",
            reserve_sms=2,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            parents[0x300] = []
            frontiers[s2_handle] = [0x300]
            graph_nodes.append(0x300)

        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=s1_handle,
            owner="Stream1KernelC",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            parents[0x201] = [0x100, 0x300]
            frontiers[s1_handle] = [0x201]
            graph_nodes.append(0x201)

    assert box["min_compute_sms"] == 5
    assert box["kernel_launches"] == [
        {
            "node": 0x300,
            "policy": "clamp_largest_axis",
            "reserve_sms": 2,
            "min_compute_sms": 1,
        },
        {
            "node": 0x201,
            "policy": "clamp_largest_axis",
            "reserve_sms": 4,
            "min_compute_sms": 1,
        },
    ]

    # 2. Stream 2 launches cooperative B under its own scope *inside* C's scope before the join:
    #    B still retains its original policy and C is recorded once.
    frontiers.clear()
    parents.clear()
    graph_nodes[:] = [0x100]
    frontiers[s1_handle] = [0x100]
    frontiers[s2_handle] = []
    parents[0x100] = []

    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=s1_handle,
            owner="Stream1KernelC",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            with capture_kernel_sm_scope(
                186,
                device=torch.device("cuda", 0),
                stream=s2_handle,
                owner="Stream2KernelB",
                reserve_sms=2,
                cooperative_grid_policy="clamp_largest_axis",
                min_compute_sms=1,
            ):
                parents[0x300] = []
                frontiers[s2_handle] = [0x300]
                graph_nodes.append(0x300)
            parents[0x201] = [0x100, 0x300]
            frontiers[s1_handle] = [0x201]
            graph_nodes.append(0x201)

    assert box["min_compute_sms"] == 5
    assert box["kernel_launches"] == [
        {
            "node": 0x300,
            "policy": "clamp_largest_axis",
            "reserve_sms": 2,
            "min_compute_sms": 1,
        },
        {
            "node": 0x201,
            "policy": "clamp_largest_axis",
            "reserve_sms": 4,
            "min_compute_sms": 1,
        },
    ]

    # 3. Ambiguous join: an unattributed cooperative B is launched on stream 2 after C's scope
    #    begins and joined before C. Ownership cannot be established, so C fails closed to the
    #    full 188-SM floor without misattributing B.
    frontiers.clear()
    parents.clear()
    graph_nodes[:] = [0x100]
    frontiers[s1_handle] = [0x100]
    frontiers[s2_handle] = []
    parents[0x100] = []

    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            184,
            device=torch.device("cuda", 0),
            stream=s1_handle,
            owner="Stream1KernelC",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            parents[0x300] = []
            frontiers[s2_handle] = [0x300]
            graph_nodes.append(0x300)
            parents[0x201] = [0x100, 0x300]
            frontiers[s1_handle] = [0x201]
            graph_nodes.append(0x201)

    assert box["min_compute_sms"] == 188
    assert box["kernel_launches"] == []


def test_w4a16_mixed_trellis_guards_cooperative_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All mixed-Trellis launchers enforce SM guards with a single SM probe."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

    active_state = {"sms": 40, "probes": 0}
    recorded_calls: list[dict[str, object]] = []
    launched: list[tuple[str, int]] = []

    def _fake_get_active_sm_count(_dev=None, stream=None, available_sms=None):
        if available_sms is not None:
            return int(available_sms)
        active_state["probes"] += 1
        return active_state["sms"]

    @contextmanager
    def _spy_scope(required_sms, **kwargs):
        recorded_calls.append({"required_sms": required_sms, **kwargs})
        with capture_kernel_sm_scope(required_sms, **kwargs) as req:
            yield req

    monkeypatch.setattr(mt, "capture_kernel_sm_scope", _spy_scope)
    monkeypatch.setattr(mt, "current_cuda_stream", lambda: 777)
    monkeypatch.setattr(mt, "get_active_sm_count", _fake_get_active_sm_count)
    monkeypatch.setattr(mt, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(
        mt,
        "pack_topk_routes_by_expert",
        lambda *_a, **_kw: (
            torch.zeros(8, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", _fake_get_active_sm_count)

    def _make_buffers():
        return SimpleNamespace(
            rotation_gate=torch.zeros(16, dtype=torch.bfloat16),
            rotation_up=torch.zeros(16, dtype=torch.bfloat16),
            fc1=torch.zeros(16, dtype=torch.bfloat16),
            activated=torch.zeros(16, dtype=torch.bfloat16),
            fc2=torch.zeros(16, dtype=torch.bfloat16),
            packed_route_indices=torch.zeros(64, dtype=torch.int32),
            block_expert_ids=torch.zeros(16, dtype=torch.int32),
            packed_route_count=torch.ones(1, dtype=torch.int32),
            expert_offsets=torch.zeros(9, dtype=torch.int32),
            expert_counts=torch.zeros(8, dtype=torch.int32),
            fc1_scratch=torch.zeros(16, dtype=torch.float32),
            fc2_scratch=torch.zeros(16, dtype=torch.float32),
            workspace=torch.zeros(1024, dtype=torch.int32),
            output=torch.zeros((1, 128), dtype=torch.bfloat16),
        )

    launch2 = SimpleNamespace(
        compiled=lambda *args, **kwargs: launched.append(("t2", int(args[-2]))),
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        size_m=4,
        moe_block_size=8,
        top_k=2,
        max_m_blocks=16,
        blocks_per_sm=2,
        sms=188,
        reserve_sms=4,
        route_pack_launches=None,
        trellis_lut_ptr=0,
        tier0_num_experts=4,
        tier1_num_experts=4,
        topk_sum=SimpleNamespace(
            compiled=lambda *a, **kw: None,
            num_experts=8,
            route_num_experts=8,
        ),
        hidden_size=128,
        output_dtype="bf16",
    )
    binding2 = SimpleNamespace(
        launch=launch2,
        device=torch.device("cuda", 0),
        route_num_experts=8,
        global_to_combined=None,
        global_to_combined_ptr=0,
        down_svh_ptr=0,
        tier_pointers=((0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)),
        descriptor_map_ptr=0,
        intermediate_rotations_ptr=0,
        gate_suh_ptr=0,
        up_suh_ptr=0,
        fc2_counts=(4, 4),
        gate_counts=(4, 4),
        up_counts=(4, 4),
        trellis_lut_ptr=0,
    )

    launch3 = SimpleNamespace(
        compiled=lambda *args, **kwargs: launched.append(("t3", int(args[-2]))),
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        size_m=4,
        moe_block_size=8,
        top_k=2,
        max_m_blocks=16,
        blocks_per_sm=2,
        sms=188,
        reserve_sms=4,
        route_pack_launches=None,
        trellis_lut_ptr=0,
        tier0_num_experts=3,
        tier1_num_experts=3,
        tier2_num_experts=2,
        topk_sum=SimpleNamespace(
            compiled=lambda *a, **kw: None,
            num_experts=8,
            route_num_experts=8,
        ),
        hidden_size=128,
        output_dtype="bf16",
    )
    binding3 = SimpleNamespace(
        launch=launch3,
        device=torch.device("cuda", 0),
        route_num_experts=8,
        global_to_combined=None,
        global_to_combined_ptr=0,
        down_svh_ptr=0,
        tier_pointers=(
            (0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0),
        ),
        descriptor_map_ptr=0,
        intermediate_rotations_ptr=0,
        gate_suh_ptr=0,
        up_suh_ptr=0,
        fc2_counts=(3, 3, 2),
        gate_counts=(3, 3, 2),
        up_counts=(3, 3, 2),
        trellis_lut_ptr=0,
    )

    launch4 = SimpleNamespace(
        compiled=lambda *args, **kwargs: launched.append(("t4", int(args[-2]))),
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        size_m=4,
        moe_block_size=8,
        top_k=2,
        max_m_blocks=16,
        blocks_per_sm=2,
        sms=188,
        reserve_sms=4,
        route_pack_launches=None,
        tier0_num_experts=2,
        tier1_num_experts=2,
        tier2_num_experts=2,
        tier3_num_experts=2,
        topk_sum=SimpleNamespace(
            compiled=lambda *a, **kw: None,
            num_experts=8,
            route_num_experts=8,
        ),
        hidden_size=128,
        output_dtype="bf16",
    )
    binding4 = SimpleNamespace(
        launch=launch4,
        device=torch.device("cuda", 0),
        route_num_experts=8,
        global_to_combined=None,
        global_to_combined_ptr=0,
        down_svh_ptr=0,
        tier_pointers=((0, 0, 0, 0, 0, 0),) * 4,
        descriptor_map_ptr=0,
        intermediate_rotations_ptr=0,
        gate_suh_ptr=0,
        up_suh_ptr=0,
        fc2_counts=(2, 2, 2, 2),
        gate_counts=(2, 2, 2, 2),
        up_counts=(2, 2, 2, 2),
        trellis_lut_ptr=0,
    )

    dev = torch.device("cuda", 0)
    x = _FakeCudaTensor(torch.zeros((1, 128), dtype=torch.bfloat16), device=dev)
    topk_ids = _FakeCudaTensor(torch.zeros((1, 2), dtype=torch.int32), device=dev)
    topk_weights = _FakeCudaTensor(torch.ones((1, 2), dtype=torch.float32), device=dev)

    for tag, owner, runner, binding in (
        ("t2", "W4A16MixedTrellisKernel", mt.run_bound_mixed_trellis, binding2),
        ("t3", "W4A16MixedTrellis3Kernel", mt.run_bound_mixed_trellis3, binding3),
        ("t4", "W4A16MixedTrellis4Kernel", mt.run_bound_mixed_trellis4, binding4),
    ):
        recorded_calls.clear()
        launched.clear()
        active_state["sms"] = 40
        active_state["probes"] = 0
        with track_capture_min_compute_sms() as box:
            runner(x, topk_weights, topk_ids, binding, _make_buffers())

        assert active_state["probes"] == 1
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["owner"] == owner
        assert recorded_calls[0]["required_sms"] == 36
        assert recorded_calls[0]["available_sms"] == 40
        assert recorded_calls[0]["reserve_sms"] == 4
        assert recorded_calls[0]["cooperative_grid_policy"] == "clamp_largest_axis"
        assert recorded_calls[0]["min_compute_sms"] == 1
        assert launched == [(tag, 72)]
        assert box["min_compute_sms"] == 5

        # Live co-residency check rejects oversized concurrent channels before launch.
        launched.clear()
        with scale_min_compute_sms(2):
            with pytest.raises(ValueError, match="requires 76 co-resident SMs"):
                runner(x, topk_weights, topk_ids, binding, _make_buffers())
        assert launched == []

        # reserve_sms >= active_sms fails closed before compiled launch.
        active_state["sms"] = 4
        launched.clear()
        with pytest.raises(ValueError, match="reserve_sms must be in"):
            runner(x, topk_weights, topk_ids, binding, _make_buffers())
        assert launched == []


def test_w4a16_fused_moe_launch_flat_guards_and_clamps_cooperative_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_w4a16_fused_moe_launch_flat clamps launch_sms, guards live SMs, and probes once."""
    from b12x.moe._shared.kernels.w4a16.kernel import fused_launch as fl

    active_state = {"sms": 40, "probes": 0}
    recorded_calls: list[dict[str, object]] = []
    launched_grids: list[int] = []

    def _fake_get_active_sm_count(_dev=None, stream=None, available_sms=None):
        if available_sms is not None:
            return int(available_sms)
        active_state["probes"] += 1
        return active_state["sms"]

    @contextmanager
    def _spy_scope(required_sms, **kwargs):
        recorded_calls.append({"required_sms": required_sms, **kwargs})
        with capture_kernel_sm_scope(required_sms, **kwargs) as req:
            yield req

    monkeypatch.setattr(fl, "capture_kernel_sm_scope", _spy_scope)
    monkeypatch.setattr(fl, "get_active_sm_count", _fake_get_active_sm_count)
    monkeypatch.setattr(fl, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(fl.cuda, "CUstream", lambda s: s)
    monkeypatch.setattr(
        fl,
        "_rot_scales_dummy",
        lambda dev: _FakeCudaTensor(torch.zeros(16, dtype=torch.float16), device=dev),
    )
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", _fake_get_active_sm_count)

    fused = SimpleNamespace(
        compiled=lambda *args: launched_grids.append(int(args[-2])),
        broadcast_suh=False,
        size_m=4,
        max_m_blocks=16,
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        element_dtype="bf16",
        fast_math=False,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        fc1_tile_k=64,
        fc1_tile_n=64,
        fc2_tile_k=64,
        fc2_tile_n=64,
        moe_block_size=8,
        weight_layout="packed",
        scale_format="e8m0_k32",
        w13_layout="packed",
        direct_topk_routes=False,
        use_expert_map=False,
        tc_decode_fused_sum=False,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=False,
        intermediate_rotation=False,
        dual_a=False,
        full_rotation=False,
        external_input_boundary=False,
        intermediate_hadamard=False,
        rotation_input_dtype="bf16",
        barrier_workspace_words=0,
        blocks_per_sm=2,
        reserve_sms=4,
    )

    dev = torch.device("cuda", 0)
    a_input = _FakeCudaTensor(torch.zeros((1, 128), dtype=torch.bfloat16), device=dev)
    w_i32 = _FakeCudaTensor(torch.zeros(64, dtype=torch.int32), device=dev)
    bf16_buf = _FakeCudaTensor(torch.zeros(64, dtype=torch.bfloat16), device=dev)
    f32_buf = _FakeCudaTensor(torch.zeros(64, dtype=torch.float32), device=dev)
    ws_buf = _FakeCudaTensor(torch.zeros(1024, dtype=torch.int32), device=dev)
    i32_buf = _FakeCudaTensor(torch.zeros(64, dtype=torch.int32), device=dev)

    def _call_flat() -> None:
        fl._w4a16_fused_moe_launch_flat(
            a_input=a_input,
            w13_arg=w_i32,
            w2_arg=w_i32,
            fc1_out=bf16_buf,
            activated=bf16_buf,
            fc2_out=bf16_buf,
            w13_scale_i32=i32_buf,
            w2_scale_i32=i32_buf,
            w13_global_scale=f32_buf,
            w2_global_scale=f32_buf,
            packed_route_indices=i32_buf,
            block_expert_ids=i32_buf,
            packed_route_count=i32_buf,
            activation_amax=None,
            layer_idx=0,
            topk_weights=f32_buf,
            fc1_scratch=f32_buf,
            fc2_scratch=f32_buf,
            workspace=ws_buf,
            m=1,
            size_m=4,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            topk=2,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            moe_block_size=8,
            max_m_blocks=16,
            element_dtype="bf16",
            fast_math=False,
            sms=188,
            max_shared_mem=96 * 1024,
            has_swiglu_limit=False,
            swiglu_limit_value=0.0,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            weight_layout="packed",
            scale_format="e8m0_k32",
            w13_layout="packed",
            fc1_tile_k=64,
            fc1_tile_n=64,
            fc2_tile_k=64,
            fc2_tile_n=64,
            direct_topk_routes=False,
            tc_decode_fused_sum=False,
            prefill_fused_sum_fp32=False,
            collect_activation_amax=False,
            stream_int=777,
            launcher=fused,
        )

    # 1. Reduced active_sms=40 clamps launch_sms=40 -> grid_x=(40-4)*2=72, floor=5, 1 probe.
    with track_capture_min_compute_sms() as box:
        _call_flat()
    assert active_state["probes"] == 1
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["owner"] == "W4A16FusedMoeKernel"
    assert recorded_calls[0]["required_sms"] == 36
    assert recorded_calls[0]["available_sms"] == 40
    assert recorded_calls[0]["reserve_sms"] == 4
    assert recorded_calls[0]["cooperative_grid_policy"] == "clamp_largest_axis"
    assert recorded_calls[0]["min_compute_sms"] == 1
    assert launched_grids == [72]
    assert box["min_compute_sms"] == 5

    # 2. Live SM residency failure under concurrent channel scaling blocks launch.
    launched_grids.clear()
    with scale_min_compute_sms(2):
        with pytest.raises(ValueError, match="requires 76 co-resident SMs"):
            _call_flat()
    assert launched_grids == []

    # 3. reserve_sms >= active_sms fails closed before compiled launch.
    active_state["sms"] = 4
    launched_grids.clear()
    with pytest.raises(ValueError, match="reserve_sms must be in"):
        _call_flat()
    assert launched_grids == []

    # 4. Non-cooperative W4A16 split schedule (e.g., BF16 ReLU^2 split NRV1/NRV2) skips
    #    capture_kernel_sm_scope entirely, contributes a 0-SM graph floor even with
    #    reserve_sms=4, makes zero SM probes, and launches cleanly at active_sms=4.
    noncoop_fused = SimpleNamespace(**vars(fused))
    noncoop_fused.weight_layout = "nrv2"
    noncoop_fused.activation = "relu2"
    noncoop_fused.cooperative_launch = False
    recorded_calls.clear()
    launched_grids.clear()
    active_state["sms"] = 4
    active_state["probes"] = 0
    with track_capture_min_compute_sms() as box:
        fl._w4a16_fused_moe_launch_flat(
            a_input=a_input,
            w13_arg=w_i32,
            w2_arg=w_i32,
            fc1_out=bf16_buf,
            activated=bf16_buf,
            fc2_out=bf16_buf,
            w13_scale_i32=i32_buf,
            w2_scale_i32=i32_buf,
            w13_global_scale=f32_buf,
            w2_global_scale=f32_buf,
            packed_route_indices=i32_buf,
            block_expert_ids=i32_buf,
            packed_route_count=i32_buf,
            activation_amax=None,
            layer_idx=0,
            topk_weights=f32_buf,
            fc1_scratch=f32_buf,
            fc2_scratch=f32_buf,
            workspace=ws_buf,
            m=1,
            size_m=4,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            topk=2,
            activation="relu2",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            moe_block_size=8,
            max_m_blocks=16,
            element_dtype="bf16",
            fast_math=False,
            sms=188,
            max_shared_mem=96 * 1024,
            has_swiglu_limit=False,
            swiglu_limit_value=0.0,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            weight_layout="nrv2",
            scale_format="e8m0_k32",
            w13_layout="packed",
            fc1_tile_k=64,
            fc1_tile_n=64,
            fc2_tile_k=64,
            fc2_tile_n=64,
            direct_topk_routes=False,
            tc_decode_fused_sum=False,
            prefill_fused_sum_fp32=False,
            collect_activation_amax=False,
            stream_int=777,
            launcher=noncoop_fused,
        )
    assert active_state["probes"] == 0
    assert recorded_calls == []
    assert box["min_compute_sms"] == 0
    assert box["kernel_launches"] == []
    assert len(launched_grids) == 1

    # 5. Verify W4A16FusedMoeKernel.split_noncoop_tiles distinguishes the non-cooperative
    #    NRV2 ReLU^2 split schedule from the packed cooperative split schedule.
    from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel

    monkeypatch.setattr(b12x_device.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        b12x_device.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            multi_processor_count=188,
            shared_memory_per_block_optin=96 * 1024,
        ),
    )
    noncoop_kernel = W4A16FusedMoeKernel(
        size_m=4,
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        activation="relu2",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=64,
        fc1_tile_k=128,
        fc2_tile_n=64,
        fc2_tile_k=128,
        moe_block_size=8,
        max_m_blocks=16,
        element_dtype="bf16",
        weight_layout="nrv2",
        scale_format="nrv2_g128",
        w13_layout="packed",
        split_projections=True,
    )
    packed_coop_split_kernel = W4A16FusedMoeKernel(
        size_m=4,
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=64,
        fc1_tile_k=128,
        fc2_tile_n=64,
        fc2_tile_k=128,
        moe_block_size=8,
        max_m_blocks=16,
        element_dtype="bf16",
        weight_layout="packed",
        scale_format="e8m0_k32",
        w13_layout="packed",
        split_projections=True,
    )
    assert noncoop_kernel.split_noncoop_tiles is True
    assert packed_coop_split_kernel.split_noncoop_tiles is False


def test_run_w4a16_moe_direct_dispatch_reuses_outer_sm_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_w4a16_moe queries get_active_sm_count once and forwards it into _w4a16_fused_moe_launch_flat."""
    from b12x.moe._shared.kernels.w4a16.kernel import (
        execution as w4a16_exec,
        fused_launch as fl,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.types import W4A16FusedMoeCompileResult

    active_state = {"sms": 40, "probes": 0}
    launched_grids: list[int] = []
    scope_calls: list[dict[str, object]] = []

    def _fake_get_active_sm_count(_dev=None, stream=None, available_sms=None):
        if available_sms is not None:
            return int(available_sms)
        active_state["probes"] += 1
        return active_state["sms"]

    @contextmanager
    def _spy_scope(required_sms, **kwargs):
        scope_calls.append({"required_sms": required_sms, **kwargs})
        with capture_kernel_sm_scope(required_sms, **kwargs) as req:
            yield req

    monkeypatch.setattr(w4a16_exec, "get_active_sm_count", _fake_get_active_sm_count)
    monkeypatch.setattr(w4a16_exec, "current_cuda_stream", lambda: 777)
    monkeypatch.setattr(
        w4a16_exec.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            shared_memory_per_block_optin=96 * 1024,
            multi_processor_count=188,
        ),
    )
    monkeypatch.setattr(
        w4a16_exec,
        "pack_topk_routes_by_expert",
        lambda *_a, **_kw: (
            _FakeCudaTensor(torch.zeros(16, dtype=torch.int32), device=dev),
            _FakeCudaTensor(torch.zeros(4, dtype=torch.int32), device=dev),
            _FakeCudaTensor(torch.ones(1, dtype=torch.int32), device=dev),
        ),
    )
    monkeypatch.setattr(
        w4a16_exec, "_w4a16_topk_sum_launch_flat", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(fl, "capture_kernel_sm_scope", _spy_scope)
    monkeypatch.setattr(fl, "get_active_sm_count", _fake_get_active_sm_count)
    monkeypatch.setattr(fl, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(fl.cuda, "CUstream", lambda s: s)
    monkeypatch.setattr(
        fl,
        "_rot_scales_dummy",
        lambda d: _FakeCudaTensor(torch.zeros(16, dtype=torch.float16), device=d),
    )
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", _fake_get_active_sm_count)

    dev = torch.device("cuda", 0)
    fused_launch = W4A16FusedMoeCompileResult(
        compiled=lambda *args: launched_grids.append(int(args[-2])),
        size_m=4,
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        element_dtype="bf16",
        fast_math=True,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        fc1_tile_n=64,
        fc1_tile_k=64,
        fc2_tile_n=64,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=16,
        blocks_per_sm=2,
        weight_layout="packed",
        w13_layout="packed",
        scale_format="e8m0_k32",
        rotation_input_dtype="bf16",
        reserve_sms=4,
        cooperative_launch=True,
    )
    prepared = SimpleNamespace(
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        is_gated=True,
        weight_layout="packed",
        scale_format="e8m0_k32",
        w13_layout="packed",
        w13=_FakeCudaTensor(torch.zeros(64, dtype=torch.int32), device=dev),
        w2=_FakeCudaTensor(torch.zeros(64, dtype=torch.int32), device=dev),
        w13_scale=_FakeCudaTensor(torch.zeros(64, dtype=torch.int32), device=dev),
        w2_scale=_FakeCudaTensor(torch.zeros(64, dtype=torch.int32), device=dev),
        w13_global_scale=_FakeCudaTensor(
            torch.ones(8, dtype=torch.float32), device=dev
        ),
        w2_global_scale=_FakeCudaTensor(torch.ones(8, dtype=torch.float32), device=dev),
        workspace=_FakeCudaTensor(torch.zeros(1024, dtype=torch.int32), device=dev),
    )
    a_input = _FakeCudaTensor(torch.zeros((1, 128), dtype=torch.bfloat16), device=dev)
    topk_weights = _FakeCudaTensor(torch.ones((1, 2), dtype=torch.float32), device=dev)
    topk_ids = _FakeCudaTensor(torch.zeros((1, 2), dtype=torch.int32), device=dev)
    output = _FakeCudaTensor(torch.zeros((1, 128), dtype=torch.bfloat16), device=dev)
    inter13 = _FakeCudaTensor(
        torch.zeros(4 * 2 * 256, dtype=torch.bfloat16), device=dev
    )
    inter2 = _FakeCudaTensor(torch.zeros(4 * 2 * 128, dtype=torch.bfloat16), device=dev)
    fc1_c_tmp = _FakeCudaTensor(
        torch.zeros(256 * 256 * 4, dtype=torch.float32), device=dev
    )
    fc2_c_tmp = _FakeCudaTensor(
        torch.zeros(256 * 256 * 4, dtype=torch.float32), device=dev
    )

    with track_capture_min_compute_sms() as box:
        w4a16_exec.run_w4a16_moe(
            a_input=a_input,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            prepared=prepared,
            output=output,
            intermediate_cache13=inter13,
            intermediate_cache2=inter2,
            fc1_c_tmp=fc1_c_tmp,
            fc2_c_tmp=fc2_c_tmp,
            activation="silu",
            fused_launch=fused_launch,
            topk_sum_launch=SimpleNamespace(
                topk=2,
                hidden_size=128,
                full_rotation=False,
                intermediate_hadamard=False,
                num_experts=0,
                route_num_experts=0,
                route_ids_dtype=torch.int32,
                use_expert_map=False,
                output_dtype="bf16",
            ),
            route_mode="packed",
            route_pack_launches=SimpleNamespace(max_packed_routes=16),
        )

    assert active_state["probes"] == 1
    assert len(scope_calls) == 1
    assert scope_calls[0]["available_sms"] == 40
    assert scope_calls[0]["required_sms"] == 36
    assert scope_calls[0]["reserve_sms"] == 4
    assert launched_grids == [72]
    assert box["min_compute_sms"] == 5


@pytest.mark.parametrize("strided_a", [False, True])
def test_get_compiled_dense_gemm_prefill_128x256_streamk_guard_and_dp_fallback(
    monkeypatch: pytest.MonkeyPatch,
    strided_a: bool,
) -> None:
    """_get_compiled_dense_gemm guards Stream-K with a single SM probe and falls back to DP on narrower partitions."""
    import cutlass
    from b12x._lib.dense_gemm import _prefill_128x256 as p128
    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy

    active_state = {"sms": 188, "probes": 0}
    launched_slots: list[int] = []

    def _fake_get_active_sm_count(_dev=None, stream=None, available_sms=None):
        if available_sms is not None:
            return int(available_sms)
        active_state["probes"] += 1
        return active_state["sms"]

    def _fake_compile(*_args, **_kwargs):
        def _run(*c_args):
            # Signature: (*ptrs, m[, a_row_stride], max_sk_slots, resolved_stream)
            launched_slots.append(int(c_args[-2]))

        return _run

    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", _fake_get_active_sm_count)
    monkeypatch.setattr(dense_compile, "b12x_compile", _fake_compile)
    monkeypatch.setattr(dense_compile, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dense_compile, "cuda_stream_from_int_or_current", lambda _s: 0)
    monkeypatch.setattr(dense_compile, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(
        dense_compile, "prefill_128x256_pdl_enabled", lambda _dev=None: False
    )
    monkeypatch.setattr(
        dense_compile, "resolve_l2_cache_bytes", lambda *a, **kw: 96 * 1024 * 1024
    )
    monkeypatch.setattr(
        dense_compile,
        "_cached_alpha_one",
        lambda _dev: _FakeCudaTensor(
            torch.ones((1,), dtype=torch.float32), device=_dev
        ),
    )

    policy = _DenseGemmPolicy(False, False, False, 1, False, False)
    dense_compile._get_compiled_dense_gemm.cache_clear()
    try:
        api = dense_compile._get_compiled_dense_gemm(
            n=512,
            k=512,
            l=1,
            c_l=1,
            a_major="k",
            b_major="k",
            c_major="n",
            ab_dtype=cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            c_dtype=cutlass.BFloat16,
            alpha_dtype=cutlass.Float32,
            sf_vec_size=32,
            mma_k=32,
            tile_k=64,
            mma_tiler_mn=(128, 256),
            cluster_shape_mn=(1, 1),
            sm_version=120,
            policy=policy,
            sm_count=188,
            load_path="tma",
            swap_ab=False,
            sfb_k_reuse=False,
            b_tile_major=False,
            strided_a=strided_a,
            prefill_streamk=True,
        )
        dev = torch.device("cuda", 0)
        m = 128  # 1 * 2 = 2 tiles -> rem_tiles = 2 on 188 SMs.
        a = _FakeCudaTensor(torch.empty((m, 512), dtype=torch.uint8), device=dev)
        b = _FakeCudaTensor(torch.empty((512, 512), dtype=torch.uint8), device=dev)
        sfa = _FakeCudaTensor(torch.empty((m, 16), dtype=torch.uint8), device=dev)
        sfb = _FakeCudaTensor(torch.empty((512, 16), dtype=torch.uint8), device=dev)
        c = _FakeCudaTensor(torch.empty((m, 512, 1), dtype=torch.bfloat16), device=dev)
        ws_bytes = p128.streamk_required_bytes(
            m, 512, 1, 512, 188, tile_m=128, tile_n=256
        )
        assert ws_bytes > 0
        ws = _FakeCudaTensor(torch.empty((ws_bytes,), dtype=torch.uint8), device=dev)

        # 1. Full 188-SM partition with workspace -> Stream-K launches, floor=1, 1 SM probe.
        active_state["sms"] = 188
        active_state["probes"] = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a, b, sfa, sfb, c, streamk_workspace_gpu=ws)
        assert active_state["probes"] == 1
        assert tracker["min_compute_sms"] == 1
        assert launched_slots == [2]

        # 2. Narrow 110-SM partition -> falls back cleanly to pure DP (max_sk_slots == 0).
        active_state["sms"] = 110
        active_state["probes"] = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a, b, sfa, sfb, c, streamk_workspace_gpu=ws)
        assert active_state["probes"] == 1
        assert tracker["min_compute_sms"] == 0
        assert launched_slots == [0]

        # 3. Pure-DP eager call without workspace -> zero SM driver probes.
        active_state["probes"] = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a, b, sfa, sfb, c, streamk_workspace_gpu=None)
        assert active_state["probes"] == 0
        assert tracker["min_compute_sms"] == 0
        assert launched_slots == [0]

        # 4. Full-wave shape (94 * 2 = 188 tiles on 188 SMs -> rem_tiles == 0) WITH
        #    workspace supplied -> zero SM driver probes and pure DP.
        m_full = 12032
        assert (
            p128.streamk_rem_tiles(m_full, 512, 1, 512, 188, tile_m=128, tile_n=256)
            == 0
        )
        a_full = _FakeCudaTensor(
            torch.empty((m_full, 512), dtype=torch.uint8), device=dev
        )
        sfa_full = _FakeCudaTensor(
            torch.empty((m_full, 16), dtype=torch.uint8), device=dev
        )
        c_full = _FakeCudaTensor(
            torch.empty((m_full, 512, 1), dtype=torch.bfloat16), device=dev
        )
        active_state["probes"] = 0
        launched_slots.clear()
        with track_capture_min_compute_sms() as tracker:
            api(a_full, b, sfa_full, sfb, c_full, streamk_workspace_gpu=ws)
        assert active_state["probes"] == 0
        assert tracker["min_compute_sms"] == 0
        assert launched_slots == [0]
    finally:
        dense_compile._get_compiled_dense_gemm.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_prefill_128x256_streamk_clamped_grid_and_green_ctx_dp_fallback() -> None:
    """Prefill128x256 Stream-K captures clampable cooperative node, replays bit-exact at reduced grids, and falls back to DP on narrower Green Contexts."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    import cuda.bindings.driver as cuda
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
    from b12x._lib.dense_gemm.compile import _get_compiled_prefill_128x256_swiglu_quant
    from b12x._lib.utils.device import get_active_sm_count
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    device = torch.device("cuda", 0)
    full_sms = get_active_sm_count(device)
    if full_sms < 64:
        pytest.skip(
            f"requires >= 64 SMs to test Green Context DP fallback, got {full_sms}"
        )

    m, n_half, k = 256, 512, 1024
    torch.manual_seed(0)
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device=device)
    b = torch.randint(0, 64, (2 * n_half, k), dtype=torch.uint8, device=device)
    sfa = torch.full((m * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb = torch.full((2 * n_half * (k // 32),), 127, dtype=torch.uint8, device=device)
    qv_dp = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm_dp = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)
    ws_bytes = streamk_required_bytes(m, n_half, 1, k, full_sms, tile_n=128)
    assert ws_bytes > 0
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

    api = _get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half, k=k, sm_count=full_sms, use_streamk=True
    )
    api(a, b, sfa, sfb, qv_dp, qsm_dp, streamk_workspace_gpu=None)
    torch.cuda.synchronize()

    qv_sk = torch.empty_like(qv_dp)
    qsm_sk = torch.empty_like(qsm_dp)
    api(a, b, sfa, sfb, qv_sk, qsm_sk, streamk_workspace_gpu=ws)
    torch.cuda.synchronize()

    cap_stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as box:
        with torch.cuda.graph(graph, stream=cap_stream):
            api(a, b, sfa, sfb, qv_sk, qsm_sk, streamk_workspace_gpu=ws)
    torch.cuda.synchronize()

    assert box["min_compute_sms"] == 1
    assert len(box["kernel_launches"]) == 1
    launch_rec = box["kernel_launches"][0]
    assert launch_rec["policy"] == "clamp_largest_axis"
    assert launch_rec["min_compute_sms"] == 1
    assert launch_rec["reserve_sms"] == 0

    coop_node = cuda.CUgraphNode(launch_rec["node"])
    err, attr = cuda.cuGraphKernelNodeGetAttribute(
        coop_node, cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
    )
    assert err == cuda.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1
    err, params = cuda.cuGraphKernelNodeGetParams(coop_node)
    assert err == cuda.CUresult.CUDA_SUCCESS and int(params.gridDimX) == full_sms

    raw_graph = cuda.CUgraph(int(graph.raw_cuda_graph()))
    for target_grid in tuple(g for g in (170, 110, 48, 40, 1) if g < full_sms):
        params.gridDimX = target_grid
        (err,) = cuda.cuGraphKernelNodeSetParams(coop_node, params)
        assert err == cuda.CUresult.CUDA_SUCCESS
        err, graph_exec = cuda.cuGraphInstantiate(raw_graph, 0)
        assert err == cuda.CUresult.CUDA_SUCCESS
        with torch.cuda.stream(cap_stream):
            qv_sk.fill_(0xFF)
            qsm_sk.fill_(0xFF)
        (err,) = cuda.cuGraphLaunch(graph_exec, cuda.CUstream(cap_stream.cuda_stream))
        assert err == cuda.CUresult.CUDA_SUCCESS
        torch.cuda.synchronize()
        (err,) = cuda.cuGraphExecDestroy(graph_exec)
        assert err == cuda.CUresult.CUDA_SUCCESS
        assert (qv_sk.int() - qv_dp.int()).abs().max().item() <= 1
        assert (qsm_sk.int() - qsm_dp.int()).abs().max().item() == 0

    streams, _resources = split_device_green_ctx_by_sm_count(device, [40])
    gc_stream = streams[0]
    qv_gc = torch.empty_like(qv_dp)
    qsm_gc = torch.empty_like(qsm_dp)
    with track_capture_min_compute_sms() as gc_box:
        api(
            a,
            b,
            sfa,
            sfb,
            qv_gc,
            qsm_gc,
            streamk_workspace_gpu=ws,
            stream_int=gc_stream.cuda_stream,
        )
    torch.cuda.synchronize()
    assert gc_box["min_compute_sms"] == 0
    assert torch.equal(qv_gc, qv_dp) and torch.equal(qsm_gc, qsm_dp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_capture_kernel_sm_scope_multi_kernel_and_default_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real CUDA graph capture attributes every cooperative node across coop->noncoop->coop and stream=None."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    from contextlib import nullcontext
    import cuda.bindings.driver as cuda
    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
    from b12x._lib.utils.device import get_active_sm_count

    device = torch.device("cuda", 0)
    full_sms = get_active_sm_count(device)
    m, n_half, k = 256, 512, 1024
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device=device)
    b = torch.randint(0, 64, (2 * n_half, k), dtype=torch.uint8, device=device)
    sfa = torch.full((m * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb = torch.full((2 * n_half * (k // 32),), 127, dtype=torch.uint8, device=device)
    qv = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)
    scratch = torch.zeros(256, dtype=torch.float32, device=device)
    ws_bytes = streamk_required_bytes(m, n_half, 1, k, full_sms, tile_n=128)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

    api = dense_compile._get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half, k=k, sm_count=full_sms, use_streamk=True
    )
    # Warm up before capture.
    api(a, b, sfa, sfb, qv, qsm, streamk_workspace_gpu=ws)
    scratch.add_(1.0)
    torch.cuda.synchronize()

    # Disable inner streamk_launch_sm_scope so only the single outer
    # capture_kernel_sm_scope attributes nodes across coop1 -> noncoop -> coop2 -> noncoop.
    monkeypatch.setattr(
        dense_compile, "streamk_launch_sm_scope", lambda *_a, **_kw: nullcontext()
    )

    cap_stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as box:
        with torch.cuda.graph(graph, stream=cap_stream):
            scratch.add_(1.0)  # pre-scope non-cooperative node
            with capture_kernel_sm_scope(
                full_sms,
                device=device,
                stream=None,
                owner="MultiKernelCoopScope",
                cooperative_grid_policy="clamp_largest_axis",
                min_compute_sms=1,
            ):
                api(a, b, sfa, sfb, qv, qsm, streamk_workspace_gpu=ws)  # coop1
                scratch.mul_(2.0)  # interior non-cooperative node
                api(a, b, sfa, sfb, qv, qsm, streamk_workspace_gpu=ws)  # coop2
                scratch.add_(3.0)  # trailing non-cooperative node at leaf frontier
    torch.cuda.synchronize()

    assert box["min_compute_sms"] == 1
    assert len(box["kernel_launches"]) == 2
    handles = [rec["node"] for rec in box["kernel_launches"]]
    assert len(set(handles)) == 2
    for rec in box["kernel_launches"]:
        assert rec["policy"] == "clamp_largest_axis"
        assert rec["min_compute_sms"] == 1
        assert rec["reserve_sms"] == 0
        err, attr = cuda.cuGraphKernelNodeGetAttribute(
            cuda.CUgraphNode(rec["node"]),
            cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
        )
        assert err == cuda.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_capture_kernel_sm_scope_two_stream_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two-stream CUDA graph join preserves stream-2 B's policy and records stream-1 C once."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    from contextlib import nullcontext
    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
    from b12x._lib.utils.device import get_active_sm_count

    device = torch.device("cuda", 0)
    full_sms = get_active_sm_count(device)
    if full_sms <= 4:
        pytest.skip(f"requires > 4 SMs for reserve_sms test, got {full_sms}")
    m, n_half, k = 256, 512, 1024
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device=device)
    b = torch.randint(0, 64, (2 * n_half, k), dtype=torch.uint8, device=device)
    sfa = torch.full((m * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb = torch.full((2 * n_half * (k // 32),), 127, dtype=torch.uint8, device=device)
    qv1 = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm1 = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)
    qv2 = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm2 = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)
    scratch = torch.zeros(256, dtype=torch.float32, device=device)
    ws_bytes = streamk_required_bytes(m, n_half, 1, k, full_sms, tile_n=128)
    ws1 = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
    ws2 = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

    api = dense_compile._get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half, k=k, sm_count=full_sms, use_streamk=True
    )
    api(a, b, sfa, sfb, qv1, qsm1, streamk_workspace_gpu=ws1)
    scratch.add_(1.0)
    torch.cuda.synchronize()

    monkeypatch.setattr(
        dense_compile, "streamk_launch_sm_scope", lambda *_a, **_kw: nullcontext()
    )

    s1 = torch.cuda.Stream(device=device)
    s2 = torch.cuda.Stream(device=device)
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()
    graph = torch.cuda.CUDAGraph(keep_graph=True)

    with track_capture_min_compute_sms() as box:
        with torch.cuda.graph(graph, stream=s1):
            ev_fork.record(s1)
            s2.wait_event(ev_fork)
            scratch.add_(1.0)  # node A on s1
            with torch.cuda.stream(s2):
                with capture_kernel_sm_scope(
                    full_sms - 2,
                    device=device,
                    stream=s2,
                    owner="Stream2CoopB",
                    reserve_sms=2,
                    cooperative_grid_policy="clamp_largest_axis",
                    min_compute_sms=1,
                ):
                    api(
                        a,
                        b,
                        sfa,
                        sfb,
                        qv2,
                        qsm2,
                        streamk_workspace_gpu=ws2,
                        stream_int=s2.cuda_stream,
                    )
                ev_join.record(s2)
            with capture_kernel_sm_scope(
                full_sms - 4,
                device=device,
                stream=s1,
                owner="Stream1CoopC",
                reserve_sms=4,
                cooperative_grid_policy="clamp_largest_axis",
                min_compute_sms=1,
            ):
                s1.wait_event(ev_join)
                api(
                    a,
                    b,
                    sfa,
                    sfb,
                    qv1,
                    qsm1,
                    streamk_workspace_gpu=ws1,
                    stream_int=s1.cuda_stream,
                )
    torch.cuda.synchronize()

    assert box["min_compute_sms"] == 5
    assert len(box["kernel_launches"]) == 2
    rec_b, rec_c = box["kernel_launches"]
    assert rec_b["node"] != rec_c["node"]
    assert rec_b["reserve_sms"] == 2 and rec_b["policy"] == "clamp_largest_axis"
    assert rec_c["reserve_sms"] == 4 and rec_c["policy"] == "clamp_largest_axis"
