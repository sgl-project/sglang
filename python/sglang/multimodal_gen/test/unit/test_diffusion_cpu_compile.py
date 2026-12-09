from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.utils.cpu_compile import (
    DiffusionCPUCompileRunner,
    can_run_cpu_compile,
    in_cpu_compile_context,
)


class _ToyTransformer(nn.Module):
    def forward(self, hidden_states, timestep):
        return hidden_states + timestep


def test_cpu_compile_runner_compiles_once_and_reuses_callable(monkeypatch):
    transformer = _ToyTransformer()
    compiled_calls = []

    def fake_compile(module, **kwargs):
        compiled_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "1")
    runner = DiffusionCPUCompileRunner(transformer, mode="default")

    hidden_states = torch.ones(2, 3)
    timestep = torch.full((2, 3), 2.0)
    first = runner(hidden_states=hidden_states, timestep=timestep)
    second = runner(hidden_states=hidden_states, timestep=timestep)

    assert torch.equal(first, torch.full((2, 3), 3.0))
    assert torch.equal(second, first)
    assert len(compiled_calls) == 1
    assert compiled_calls[0]["dynamic"] is True


def test_cpu_compile_runner_falls_back_after_compile_failure(monkeypatch):
    transformer = _ToyTransformer()

    def fail_compile(*args, **kwargs):
        raise RuntimeError("unsupported op")

    monkeypatch.setattr(torch, "compile", fail_compile)
    runner = DiffusionCPUCompileRunner(transformer, mode="default")

    output = runner(hidden_states=torch.ones(1, 2), timestep=torch.ones(1, 2))

    assert torch.equal(output, torch.full((1, 2), 2.0))
    assert runner.compile_failed


def test_cpu_compile_runner_can_disable_dynamic_shapes(monkeypatch):
    transformer = _ToyTransformer()
    compiled_calls = []

    def fake_compile(module, **kwargs):
        compiled_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "0")
    runner = DiffusionCPUCompileRunner(transformer, mode="default")

    runner(hidden_states=torch.ones(1, 2), timestep=torch.ones(1, 2))

    assert compiled_calls[0]["dynamic"] is False


def test_cpu_compile_runner_marks_diffusion_shape_axes_dynamic(monkeypatch):
    class _ShapeProbeTransformer(nn.Module):
        def forward(self, hidden_states, timestep, encoder_hidden_states=None):
            del timestep, encoder_hidden_states
            return hidden_states

    transformer = _ShapeProbeTransformer()
    marked = []

    def fake_compile(module, **kwargs):
        return module

    def fake_mark_dynamic(tensor, dim, *args, **kwargs):
        marked.append((tuple(tensor.shape), dim))

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch._dynamo, "maybe_mark_dynamic", fake_mark_dynamic)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "1")
    runner = DiffusionCPUCompileRunner(transformer, mode="default")

    runner(
        hidden_states=torch.ones(2, 4, 3, 8, 8),
        encoder_hidden_states=torch.ones(2, 16, 32),
        timestep=torch.ones(2),
    )

    assert {(shape, dim) for shape, dim in marked} == {
        ((2, 4, 3, 8, 8), 0),
        ((2, 4, 3, 8, 8), 2),
        ((2, 4, 3, 8, 8), 3),
        ((2, 4, 3, 8, 8), 4),
        ((2, 16, 32), 0),
        ((2, 16, 32), 1),
        ((2,), 0),
    }


def test_cpu_compile_runner_marks_ti2v_and_nested_conditioning_axes(monkeypatch):
    class _ShapeProbeTransformer(nn.Module):
        def forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
        ):
            del timestep, encoder_hidden_states, encoder_hidden_states_image
            return hidden_states

    marked = []

    def fake_compile(module, **kwargs):
        return module

    def fake_mark_dynamic(tensor, dim, *args, **kwargs):
        marked.append((tuple(tensor.shape), dim))

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(torch._dynamo, "maybe_mark_dynamic", fake_mark_dynamic)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "1")
    runner = DiffusionCPUCompileRunner(_ShapeProbeTransformer(), mode="default")

    runner(
        hidden_states=torch.ones(2, 4, 3, 8, 8),
        timestep=torch.ones(2, 12),
        encoder_hidden_states=[torch.ones(2, 16, 32)],
        encoder_hidden_states_image=[torch.ones(2, 4, 32)],
    )

    assert {(shape, dim) for shape, dim in marked} == {
        ((2, 4, 3, 8, 8), 0),
        ((2, 4, 3, 8, 8), 2),
        ((2, 4, 3, 8, 8), 3),
        ((2, 4, 3, 8, 8), 4),
        ((2, 12), 0),
        ((2, 12), 1),
        ((2, 16, 32), 0),
        ((2, 16, 32), 1),
        ((2, 4, 32), 0),
        ((2, 4, 32), 1),
    }


def test_cpu_compile_runner_static_mode_falls_back_on_unseen_serving_shape(monkeypatch):
    compiled_invocations = []
    compile_configs = []

    class _TrackingTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.eager_calls = 0

        def forward(self, hidden_states, timestep):
            if not in_cpu_compile_context():
                self.eager_calls += 1
            return hidden_states + timestep

    transformer = _TrackingTransformer()

    def fake_compile(module, **kwargs):
        compile_configs.append(kwargs)

        def _wrapped(**call_kwargs):
            compiled_invocations.append(tuple(call_kwargs["hidden_states"].shape))
            return module(**call_kwargs)

        return _wrapped

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "0")
    runner = DiffusionCPUCompileRunner(transformer, mode="default")

    warmup_req = SimpleNamespace(
        is_warmup=True,
        extra={},
        enable_teacache=False,
        enable_spectrum=False,
    )
    serving_req = SimpleNamespace(
        is_warmup=False,
        extra={},
        enable_teacache=False,
        enable_spectrum=False,
    )

    # Warmup captures (1, 16, 5, 8, 8)
    with set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=warmup_req
    ):
        runner(
            hidden_states=torch.ones(1, 16, 5, 8, 8),
            timestep=torch.ones(1),
        )

    assert len(compile_configs) == 1
    assert len(compiled_invocations) == 1
    assert transformer.eager_calls == 0

    # Serving same shape -> hits compiled graph
    with set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=serving_req
    ):
        runner(
            hidden_states=torch.ones(1, 16, 5, 8, 8),
            timestep=torch.ones(1),
        )
        assert len(compile_configs) == 1
        assert len(compiled_invocations) == 2
        assert transformer.eager_calls == 0

        # Serving unseen shape -> falls back to eager without static recompile
        out = runner(
            hidden_states=torch.ones(1, 16, 21, 16, 16),
            timestep=torch.ones(1),
        )
        assert out.shape == (1, 16, 21, 16, 16)
        assert len(compile_configs) == 1
        assert len(compiled_invocations) == 2
        assert transformer.eager_calls == 1


def test_cpu_compile_runner_dynamic_reuses_across_spatiotemporal_shapes(monkeypatch):
    compile_calls = []

    def fake_compile(module, **kwargs):
        compile_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "1")
    runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")

    for shape in [(1, 16, 5, 8, 8), (1, 16, 21, 30, 52), (1, 16, 31, 44, 80)]:
        runner(
            hidden_states=torch.ones(*shape),
            timestep=torch.ones(1),
        )

    assert len(compile_calls) == 1


def test_cpu_compile_runner_preserves_quality_and_bypasses_incompatible_requests(
    monkeypatch,
):
    observed_qualities = []

    class _QualityProbe(nn.Module):
        def forward(self, hidden_states, timestep):
            del timestep
            observed_qualities.append(
                (in_cpu_compile_context(), get_forward_context().quality)
            )
            return hidden_states

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    runner = DiffusionCPUCompileRunner(_QualityProbe(), mode="default")

    normal_req = SimpleNamespace(
        is_warmup=False,
        extra={},
        enable_teacache=False,
        enable_spectrum=False,
    )
    teacache_req = SimpleNamespace(
        is_warmup=False,
        extra={},
        enable_teacache=True,
        enable_spectrum=False,
    )

    with set_forward_context(
        current_timestep=0,
        attn_metadata=None,
        forward_batch=normal_req,
        quality="lossless",
    ):
        runner(hidden_states=torch.ones(1, 4), timestep=torch.ones(1, 4))

    with set_forward_context(
        current_timestep=0,
        attn_metadata=None,
        forward_batch=teacache_req,
        quality="high",
    ):
        runner(hidden_states=torch.ones(1, 4), timestep=torch.ones(1, 4))

    assert observed_qualities == [(True, "lossless"), (False, "high")]
    assert can_run_cpu_compile(
        _ToyTransformer(),
        server_args=SimpleNamespace(sp_degree=2, ulysses_degree=1, ring_degree=1),
    ) == (False, "sequence parallelism is configured")
    assert can_run_cpu_compile(_ToyTransformer(), cache_dit_enabled=True) == (
        False,
        "Cache-DiT hooks are active",
    )


def test_shm_collective_fake_ops_accept_group_handle():
    DiffusionCPUCompileRunner._register_cpu_compile_ops(tp_size=2)
    if not hasattr(torch.ops, "sgl_kernel"):
        return

    with torch._subclasses.FakeTensorMode():
        x = torch.empty((2, 4), dtype=torch.bfloat16)
        if hasattr(torch.ops.sgl_kernel, "shm_allgather"):
            gathered = torch.ops.sgl_kernel.shm_allgather(x, 0, 3)
            assert gathered.shape == (4, 4)
        if hasattr(torch.ops.sgl_kernel, "shm_alltoall"):
            out = torch.empty_like(x)
            ret = torch.ops.sgl_kernel.shm_alltoall(out, x, 3)
            assert ret is None


def test_cpu_compile_runner_marks_dataclass_inputs_dynamic(monkeypatch):
    @dataclass
    class _Inputs:
        hidden_states: torch.Tensor

    class _DataclassProbeTransformer(nn.Module):
        def forward(self, hidden_states):
            return hidden_states.hidden_states

    marked = []

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    monkeypatch.setattr(
        torch._dynamo,
        "maybe_mark_dynamic",
        lambda tensor, dim, *args, **kwargs: marked.append((tuple(tensor.shape), dim)),
    )
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "1")
    runner = DiffusionCPUCompileRunner(_DataclassProbeTransformer(), mode="default")

    runner(
        hidden_states=_Inputs(
            hidden_states=torch.ones(2, 4, 3, 8, 8),
        )
    )

    assert {(shape, dim) for shape, dim in marked} == {
        ((2, 4, 3, 8, 8), 0),
        ((2, 4, 3, 8, 8), 2),
        ((2, 4, 3, 8, 8), 3),
        ((2, 4, 3, 8, 8), 4),
    }


def test_cpu_compile_runner_has_compiled_signature_for_static_multi_shape(
    monkeypatch,
):
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "0")
    runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")

    warmed = {
        "hidden_states": torch.ones(1, 2),
        "timestep": torch.ones(1, 2),
    }
    unseen = {
        "hidden_states": torch.ones(1, 3),
        "timestep": torch.ones(1, 3),
    }

    runner(**warmed)

    assert runner.has_compiled_signature(warmed)
    assert not runner.has_compiled_signature(unseen)


def test_cpu_compile_runner_real_dynamo_dynamic_smoke(monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", "1")
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.utils.cpu_compile.build_torch_compile_kwargs",
        lambda mode=None: {"backend": "eager"},
    )
    runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")

    out1 = runner(
        hidden_states=torch.ones(1, 4, 2, 4, 4),
        timestep=torch.full((1,), 2.0),
    )
    out2 = runner(
        hidden_states=torch.ones(1, 4, 3, 6, 6),
        timestep=torch.full((1,), 3.0),
    )

    assert not runner.compile_failed
    assert len(runner._compiled_graphs) == 1
    assert torch.equal(out1, torch.full((1, 4, 2, 4, 4), 3.0))
    assert torch.equal(out2, torch.full((1, 4, 3, 6, 6), 4.0))
