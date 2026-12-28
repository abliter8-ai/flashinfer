from __future__ import annotations

import ast
from contextlib import contextmanager
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import bf16_vocab_projection as projection
from b12x.gemm.bf16_vocab_projection import _kernel, _preparation
from b12x.gemm.bf16_vocab_projection._tuning import TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

_ROW = projection.Bf16VocabProjectionConfig(
    backend="triton", algorithm="row", block_k=256, num_warps=8
)
_TORCH = projection.Bf16VocabProjectionConfig(
    backend="torch", algorithm="torch", block_k=0, num_warps=0
)


@pytest.mark.parametrize("name", ["max_tokens", "in_features", "out_features"])
@pytest.mark.parametrize("value", [True, 1.5, 0, -1])
def test_caps_rejects_bool_and_non_int_dimensions(name, value) -> None:
    dimensions = {"max_tokens": 2, "in_features": 256, "out_features": 512}
    dimensions[name] = value
    with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
        projection.Caps(device="cpu", **dimensions)


def test_kernel_widens_program_ids_to_int64() -> None:
    tree = ast.parse(inspect.getsource(_kernel))
    kernels = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    for name in ("_row_kernel", "_row_loop_kernel"):
        assignments = {
            node.targets[0].id: ast.unparse(node.value)
            for node in kernels[name].body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        assert assignments["vocab_row"] == "tl.program_id(0).to(tl.int64)"
        assert assignments["token_row"] == "tl.program_id(1).to(tl.int64)"
        for call in ast.walk(kernels[name]):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "tl"
                and call.func.attr in ("load", "store")
            ):
                assert "tl.program_id" not in ast.unparse(call.args[0])


@pytest.mark.parametrize(
    ("max_tokens", "out_features"),
    [(1, 2**31), (8, 2**28)],
)
def test_triton_rejects_oversized_vocab_grid_and_tuning_falls_back_to_torch(
    max_tokens: int, out_features: int
) -> None:
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="Synthetic SM120",
    )
    for effort in ("default", "audit"):
        query = projection.Bf16VocabProjectionQuery(
            dtype="bfloat16",
            max_tokens=max_tokens,
            in_features=256,
            out_features=out_features,
            autotune_effort=effort,
        )
        assert TUNING.configure(query, device=sm120).default == _TORCH
        choices = [cfg for _, cfg in TUNING.choices(query, sm120)]
        assert choices == [_TORCH]
        with pytest.raises(ValueError, match=r"max_tokens \* out_features < 2\*\*31"):
            TUNING.validate_config(query, _ROW, sm120)
    payload = dict(
        dtype="bfloat16",
        max_tokens=max_tokens,
        in_features=256,
        out_features=out_features,
    )
    with pytest.raises(ValueError, match=r"max_tokens \* out_features < 2\*\*31"):
        _preparation.compile_vocab_projection(payload, _ROW.to_dict(), 0)
    assert _preparation.compile_vocab_projection(payload, _TORCH.to_dict(), 0) == {}


def _misaligned_like(tensor):
    buf = tensor.new_empty(tensor.numel() + 1).normal_()
    view = buf[1:].view_as(tensor)
    assert view.is_contiguous() and view.data_ptr() % 16 == 2
    return view


def _check_triton_guards(plan, source, weight, *, bind, run):
    def reject(x, w, message, error=ValueError):
        with pytest.raises(error, match=message):
            bind(plan=plan, source=x, weight=w)
        with pytest.raises(error, match=message):
            run(x, w)

    reject(source.flatten(), weight, "source must have")
    reject(source[:0], weight, "source must have")
    reject(source.new_empty((3, 256)), weight, "source must have")
    reject(source[:, :128], weight, "source K")
    reject(source, weight[:-1], "weight must have shape")
    reject(source.half(), weight, "source must have dtype", TypeError)
    reject(source, weight.half(), "weight must have dtype", TypeError)
    reject(source.new_empty((1, 512))[:, ::2], weight, "source must be contiguous")
    reject(source, weight[:1].expand_as(weight), "weight must be contiguous")
    if not source.is_cuda:
        reject(source.to("meta"), weight, "source must be on")
        reject(source, weight.to("meta"), "weight must be on")
    x, w = _misaligned_like(source), _misaligned_like(weight)
    reject(x, weight, "source must be 16-byte aligned")
    reject(source, w, "weight must be 16-byte aligned")
    return x, w


def test_prepared_run_validates_inputs_alignment_and_cuda_device_context(monkeypatch):
    def materialize(device, config):
        caps = projection.Caps(
            device=device, max_tokens=2, in_features=256, out_features=512
        )
        plan = projection.plan(caps, override=config)
        state = plan._materialize(
            SimpleNamespace(config=config), SimpleNamespace(ordinal=caps.device.index)
        )
        return plan, state

    events = []

    class Launcher:
        __b12x_dependencies__ = ()

        def __getitem__(self, grid):
            assert grid == (512, 1, 1)
            return lambda *args: events.append("launch")

    monkeypatch.setattr(
        _preparation,
        "compile_vocab_projection",
        lambda *args: {"projection": Launcher()},
    )
    source = torch.ones((1, 256), dtype=torch.bfloat16)
    weight = torch.ones((512, 256), dtype=torch.bfloat16)
    plan, state = materialize("cpu", _ROW)
    x, w = _check_triton_guards(plan, source, weight, bind=state.bind, run=state.run)
    torch_plan, torch_state = materialize("cpu", _TORCH)
    binding = torch_state.bind(plan=torch_plan, source=x, weight=w)
    torch.testing.assert_close(
        torch_state.run(binding.source, binding.weight),
        torch.nn.functional.linear(x, w),
    )

    class CudaTensor(torch.Tensor):
        device = torch.device("cuda:1")
        is_cuda = True

    @contextmanager
    def select_device(device):
        assert device == CudaTensor.device
        events.append("enter")
        yield
        events.append("exit")

    output = torch.empty((1, 512), dtype=torch.bfloat16)

    def allocate(shape, *, dtype, device):
        assert shape == output.shape and dtype == output.dtype
        assert device == CudaTensor.device
        events.append("allocate")
        return output

    def linear(x, w):
        events.append("linear")
        return output

    monkeypatch.setattr(torch.cuda, "device", select_device)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    source, weight = source.as_subclass(CudaTensor), weight.as_subclass(CudaTensor)
    for config, expected in ((_ROW, ["allocate", "launch"]), (_TORCH, ["linear"])):
        _, state = materialize(CudaTensor.device, config)
        assert state.run(source, weight) is output
        assert events == ["enter", *expected, "exit"]
        events.clear()


def test_triton_rejects_int32_grid_product_overflow_while_torch_allows_it(
    monkeypatch,
) -> None:
    caps = projection.Caps(
        device="meta", max_tokens=8_192, in_features=256, out_features=262_145
    )
    source = torch.empty((8_192, 256), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((262_145, 256), dtype=torch.bfloat16, device="meta")

    class Launcher:
        __b12x_dependencies__ = ()

        def __getitem__(self, grid):
            raise AssertionError(f"oversized grid {grid} should not launch")

    monkeypatch.setattr(
        _preparation,
        "compile_vocab_projection",
        lambda *args: {"projection": Launcher()},
    )
    triton_plan = projection.plan(caps, override=_ROW)
    triton_state = triton_plan._materialize(
        SimpleNamespace(config=_ROW), SimpleNamespace(ordinal=None)
    )
    with pytest.raises(ValueError, match=r"rows \* out_features < 2\*\*31"):
        triton_state.bind(plan=triton_plan, source=source, weight=weight)
    with pytest.raises(ValueError, match=r"rows \* out_features < 2\*\*31"):
        triton_state.run(source, weight)

    torch_plan = projection.plan(caps, override=_TORCH)
    torch_state = torch_plan._materialize(
        SimpleNamespace(config=_TORCH), SimpleNamespace(ordinal=None)
    )
    binding = torch_state.bind(plan=torch_plan, source=source, weight=weight)
    out = torch_state.run(binding.source, binding.weight)
    assert out.shape == (8_192, 262_145)
    assert out.dtype == torch.bfloat16


def test_unknown_device_default_uses_selected_torch_backend() -> None:
    query = projection.Bf16VocabProjectionQuery(
        dtype="bfloat16",
        max_tokens=1,
        in_features=2_560,
        out_features=248_320,
    )
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(9, 0),
        sm_count=120,
        product_name="Synthetic GPU",
    )

    config = TUNING.configure(query, device=device).default

    assert config.backend == "torch"


def _prepare(session, caps, config, source, weight):
    plan = projection.plan(caps, override=config)
    request = plan.request(
        name=config.algorithm,
        prepare_call=lambda state: PreparedCall(run=lambda: state.run(source, weight)),
    )
    session.prepare((request,))
    return plan


@cuda_required
def test_triton_rejects_misaligned_views_and_bad_direct_op_inputs() -> None:
    device = torch.device("cuda")
    caps = projection.Caps(
        device=device, max_tokens=2, in_features=256, out_features=512
    )
    source = torch.ones((1, 256), dtype=torch.bfloat16, device=device)
    weight = torch.ones((512, 256), dtype=torch.bfloat16, device=device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        plan = _prepare(session, caps, _ROW, source, weight)
        torch_plan = _prepare(session, caps, _TORCH, source, weight)
        x, w = _check_triton_guards(
            plan,
            source,
            weight,
            bind=projection.bind,
            run=lambda x, w: torch.ops.b12x.bf16_vocab_projection(x, w, plan.handle),
        )
        binding = projection.bind(torch_plan, source=x, weight=w)
        torch.testing.assert_close(
            projection.run(binding), torch.nn.functional.linear(x, w)
        )
        aligned = projection.bind(plan, source=source, weight=weight)
        torch.testing.assert_close(
            projection.run(aligned), torch.nn.functional.linear(source, weight)
        )


@cuda_required
def test_triton_handles_weight_offset_beyond_int32_elements() -> None:
    device = torch.device("cuda")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 6 * 1024**3:
        pytest.skip("requires 6 GiB of free CUDA memory")
    caps = projection.Caps(
        device=device, max_tokens=1, in_features=8_192, out_features=262_145
    )
    source = torch.ones((1, 8_192), dtype=torch.bfloat16, device=device)
    weight = torch.zeros((262_145, 8_192), dtype=torch.bfloat16, device=device)
    out = None
    try:
        weight[0].fill_(1.0)
        weight[-1].fill_(2.0)
        with PreparationSession(
            device=device, autotune=False, compile_workers=0, prime=False
        ) as session:
            for algorithm, block_k, num_warps in (("row", 8192, 8), ("loop", 1024, 4)):
                config = projection.Bf16VocabProjectionConfig(
                    backend="triton",
                    algorithm=algorithm,
                    block_k=block_k,
                    num_warps=num_warps,
                )
                plan = _prepare(session, caps, config, source, weight)
                out = projection.run(
                    projection.bind(plan, source=source, weight=weight)
                )
                assert out[0, 0].item() == 8192.0
                assert out[0, 1].item() == 0.0
                assert out[0, -1].item() == 16384.0
    finally:
        del weight, out
        torch.cuda.empty_cache()


@cuda_required
def test_prepared_projection_matches_reference_and_replays_graph() -> None:
    torch.manual_seed(4)
    device = torch.device("cuda")
    source = torch.randn(1, 256, device=device, dtype=torch.bfloat16)
    weight = torch.randn(4_096, 256, device=device, dtype=torch.bfloat16)
    declaration = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=1,
            in_features=256,
            out_features=4_096,
        ),
        override=_ROW,
    )

    def prepare_call(state):
        return PreparedCall(run=lambda: state.run(source, weight))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="vocab",
                    prepare_call=prepare_call,
                ),
            )
        )
        binding = projection.bind(
            declaration,
            source=source,
            weight=weight,
        )
        expected = torch.nn.functional.linear(source, weight)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = projection.run(binding)
        actual.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)

    torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-2, atol=1e-2)
