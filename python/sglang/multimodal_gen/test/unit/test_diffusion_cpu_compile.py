import torch
from torch import nn

from sglang.multimodal_gen.runtime.utils.cpu_compile import DiffusionCPUCompileRunner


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
