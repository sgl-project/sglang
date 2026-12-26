import inspect
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

import sglang.multimodal_gen.runtime.utils.cpu_compile as cpu_compile_module
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.utils.cpu_compile import (
    DiffusionCPUCompileRunner,
    _dynamic_dims,
    can_run_cpu_compile,
    in_cpu_compile_context,
)


class _ToyTransformer(nn.Module):
    def forward(self, hidden_states, timestep):
        return hidden_states + timestep


class _ToyRegionalBlock(nn.Module):
    def __init__(self, *, fail_when_compiled=False):
        super().__init__()
        self.fail_when_compiled = fail_when_compiled
        self.execution_modes = []
        self.forward_batches = []

    def forward(self, hidden_states, timestep, text_kv=None):
        compiled = in_cpu_compile_context()
        self.execution_modes.append(compiled)
        try:
            self.forward_batches.append(get_forward_context().forward_batch)
        except AssertionError:
            self.forward_batches.append(None)
        if self.fail_when_compiled and compiled:
            raise RuntimeError("compile error")

        output = hidden_states + timestep
        if text_kv is not None:
            output = output + text_kv[0].mean() + text_kv[1].mean()
        return output


class _ToyRegionalTransformer(nn.Module):
    _compile_conditions = [lambda name, module: isinstance(module, _ToyRegionalBlock)]

    def __init__(self, *, num_blocks=1, fail_when_compiled_block=None):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _ToyRegionalBlock(fail_when_compiled=index == fail_when_compiled_block)
                for index in range(num_blocks)
            ]
        )
        self.projection_calls = 0
        self.outer_forward_batches = []

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states=None,
        text_kv=None,
    ):
        try:
            request = get_forward_context().forward_batch
        except AssertionError:
            request = None
        self.outer_forward_batches.append(request)

        if text_kv is None and encoder_hidden_states is not None:
            if request is None:
                text_kv = (encoder_hidden_states, encoder_hidden_states * 2)
            else:
                cache = request.extra.setdefault("toy_text_kv", {})
                key = id(encoder_hidden_states)
                text_kv = cache.get(key)
                if text_kv is None:
                    self.projection_calls += 1
                    text_kv = (encoder_hidden_states, encoder_hidden_states * 2)
                    cache[key] = text_kv

        for block in self.blocks:
            hidden_states = block(hidden_states, timestep, text_kv=text_kv)
        return hidden_states


def _toy_request(*, is_warmup=False):
    return SimpleNamespace(
        is_warmup=is_warmup,
        extra={},
        enable_teacache=False,
        enable_spectrum=False,
    )


def _run_with_request(runner, request, **kwargs):
    with set_forward_context(
        current_timestep=0,
        attn_metadata=None,
        forward_batch=request,
    ):
        return runner(**kwargs)


def _expected_regional_output(hidden_states, timestep, text_kv, num_blocks):
    output = hidden_states
    for _ in range(num_blocks):
        output = output + timestep
        if text_kv is not None:
            output = output + text_kv[0].mean() + text_kv[1].mean()
    return output


def test_cpu_compile_runner_defaults_to_static_when_dynamic_shape_is_unset(monkeypatch):
    monkeypatch.delenv("SGLANG_TORCH_DYNAMIC_SHAPE", raising=False)

    runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")

    assert runner.dynamic is False


def test_register_ops_does_not_mutate_inductor_freezing_on_non_cpu(monkeypatch):
    import torch._inductor.config as inductor_config

    monkeypatch.setattr(cpu_compile_module.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(cpu_compile_module, "_CPU_DIFFUSION_OPS_REGISTERED", False)
    monkeypatch.setattr(inductor_config, "freezing", False)

    DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")

    assert inductor_config.freezing is False


def test_cpu_compile_runner_compiles_once_and_reuses_callable(monkeypatch):
    transformer = _ToyTransformer()
    compiled_calls = []

    def fake_compile(module, **kwargs):
        compiled_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "0")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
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


def test_cpu_compile_runner_skips_dynamic_axes_of_size_zero_or_one(monkeypatch):
    class _ShapeProbeTransformer(nn.Module):
        def forward(self, hidden_states, timestep):
            del timestep
            return hidden_states

    marked = []

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    monkeypatch.setattr(
        torch._dynamo,
        "maybe_mark_dynamic",
        lambda tensor, dim, *args, **kwargs: marked.append((tuple(tensor.shape), dim)),
    )
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    runner = DiffusionCPUCompileRunner(_ShapeProbeTransformer(), mode="default")

    runner(
        hidden_states=torch.ones(1, 4, 3, 8, 8),
        timestep=torch.ones(1),
    )

    assert set(marked) == {
        ((1, 4, 3, 8, 8), 2),
        ((1, 4, 3, 8, 8), 3),
        ((1, 4, 3, 8, 8), 4),
    }


def test_cpu_compile_runner_isolates_zero_one_signature_bucket(monkeypatch):
    compile_calls = []

    def fake_compile(module, **kwargs):
        compile_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")

    for shape in ((1, 4, 3, 8, 8), (2, 4, 3, 8, 8)):
        runner(hidden_states=torch.ones(*shape), timestep=torch.ones(1))

    assert len(compile_calls) == 2
    assert len(runner._compiled_graphs) == 2

    runner(hidden_states=torch.ones(4, 4, 5, 16, 16), timestep=torch.ones(1))

    assert len(compile_calls) == 2
    assert len(runner._compiled_graphs) == 2


def test_cpu_compile_runner_scopes_duck_shape_to_dynamic_mode(monkeypatch):
    import torch.fx.experimental._config as fx_config

    observed = []

    def fake_compile(module, **kwargs):
        def _compiled(**call_kwargs):
            observed.append(fx_config.use_duck_shape)
            return module(**call_kwargs)

        return _compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(fx_config, "use_duck_shape", True)

    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    dynamic_runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")
    dynamic_runner(hidden_states=torch.ones(2, 3), timestep=torch.ones(2, 3))
    assert observed[-1] is False
    assert fx_config.use_duck_shape is True

    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "0")
    static_runner = DiffusionCPUCompileRunner(_ToyTransformer(), mode="default")
    static_runner(hidden_states=torch.ones(2, 3), timestep=torch.ones(2, 3))
    assert observed[-1] is True
    assert fx_config.use_duck_shape is True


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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "0")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "0")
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
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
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


def test_regional_compile_keeps_outer_request_context_and_text_kv_cache(monkeypatch):
    compiled_calls = []

    def fake_compile(module, **kwargs):
        compiled_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    transformer = _ToyRegionalTransformer(num_blocks=2)
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    request = _toy_request()
    hidden_states = torch.ones(1, 4, 8)
    timestep = torch.full((1, 1, 1), 2.0)
    encoder_hidden_states = torch.full((1, 4, 8), 3.0)
    text_kv = (encoder_hidden_states, encoder_hidden_states * 2)
    kwargs = {
        "hidden_states": hidden_states,
        "timestep": timestep,
        "encoder_hidden_states": encoder_hidden_states,
    }

    first = _run_with_request(runner, request, **kwargs)
    second = _run_with_request(runner, request, **kwargs)

    expected = _expected_regional_output(hidden_states, timestep, text_kv, num_blocks=2)
    assert torch.equal(first, expected)
    assert torch.equal(second, expected)
    assert transformer.projection_calls == 1
    assert transformer.outer_forward_batches == [request, request]
    assert all("forward" not in vars(block) for block in transformer.blocks)
    assert all(
        block.execution_modes == [True, True] and block.forward_batches == [None, None]
        for block in transformer.blocks
    )
    assert len(compiled_calls) == 2
    assert len(runner._compiled_blocks) == 2


def test_regional_compile_static_miss_runs_full_eager_without_compiling_blocks(
    monkeypatch,
):
    compile_calls = []

    def fake_compile(module, **kwargs):
        compile_calls.append(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "0")
    transformer = _ToyRegionalTransformer(num_blocks=2)
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    warm_kwargs = {
        "hidden_states": torch.ones(1, 4, 8),
        "timestep": torch.ones(1, 1, 1),
        "encoder_hidden_states": torch.ones(1, 4, 8),
    }
    warm_request = _toy_request(is_warmup=True)
    _run_with_request(runner, warm_request, **warm_kwargs)

    assert runner.has_compiled_signature(warm_kwargs)
    assert len(runner._compiled_blocks) == 2
    compiled_block_count = len(runner._compiled_blocks)

    serving_request = _toy_request()
    _run_with_request(runner, serving_request, **warm_kwargs)
    assert len(runner._compiled_blocks) == compiled_block_count

    unseen_kwargs = {
        "hidden_states": torch.ones(1, 6, 8),
        "timestep": torch.ones(1, 1, 1),
        "encoder_hidden_states": torch.ones(1, 6, 8),
    }
    assert not runner.has_compiled_signature(unseen_kwargs)
    output = _run_with_request(runner, serving_request, **unseen_kwargs)

    assert output.shape == (1, 6, 8)
    assert len(compile_calls) == compiled_block_count
    assert len(runner._compiled_blocks) == compiled_block_count
    assert transformer.blocks[0].execution_modes == [True, True, False]
    assert transformer.blocks[1].execution_modes == [True, True, False]


def test_regional_compile_atomic_fallback_on_block_failure(monkeypatch):
    compile_calls = []

    def fake_compile(module, **kwargs):
        compile_calls.append(module)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    transformer = _ToyRegionalTransformer(num_blocks=2, fail_when_compiled_block=1)
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    request = _toy_request()
    hidden_states = torch.ones(1, 4, 8)
    timestep = torch.ones(1, 1, 1)
    encoder_hidden_states = torch.ones(1, 4, 8)
    kwargs = {
        "hidden_states": hidden_states,
        "timestep": timestep,
        "encoder_hidden_states": encoder_hidden_states,
    }

    output = _run_with_request(runner, request, **kwargs)

    assert runner.compile_failed
    assert not runner._compiled_blocks
    assert not runner._captured_top_keys
    assert torch.equal(
        output,
        _expected_regional_output(
            hidden_states,
            timestep,
            (encoder_hidden_states, encoder_hidden_states * 2),
            num_blocks=2,
        ),
    )
    assert transformer.blocks[0].execution_modes == [True, False]
    assert transformer.blocks[1].execution_modes == [True, False]

    subsequent = _run_with_request(runner, request, **kwargs)
    assert torch.equal(subsequent, output)
    assert len(compile_calls) == 2
    assert transformer.blocks[0].execution_modes[-1] is False
    assert transformer.blocks[1].execution_modes[-1] is False


def test_regional_compile_reset_disables_without_breaking_eager(monkeypatch):
    compile_calls = []

    def fake_compile(module, **kwargs):
        compile_calls.append(module)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    transformer = _ToyRegionalTransformer(num_blocks=2)
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    request = _toy_request(is_warmup=True)
    kwargs = {
        "hidden_states": torch.ones(1, 4, 8),
        "timestep": torch.ones(1, 1, 1),
        "encoder_hidden_states": torch.ones(1, 4, 8),
    }
    first = _run_with_request(runner, request, **kwargs)
    assert runner._compiled_blocks
    compile_count = len(compile_calls)

    runner.reset(disabled_reason="LoRA changed")
    second = _run_with_request(runner, request, **kwargs)

    assert not runner._compiled_blocks
    assert not runner._captured_top_keys
    assert torch.equal(second, first)
    assert len(compile_calls) == compile_count
    assert transformer.blocks[0].execution_modes == [True, False]
    assert transformer.blocks[1].execution_modes == [True, False]


def test_regional_compile_real_dynamo_dynamic_smoke(monkeypatch):
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.utils.cpu_compile.build_torch_compile_kwargs",
        lambda mode=None: {"backend": "eager"},
    )
    transformer = _ToyRegionalTransformer()
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    outputs = []
    inputs = []
    for seq_len in (4, 7):
        hidden_states = torch.ones(1, seq_len, 8)
        timestep = torch.full((1, 1, 1), 2.0)
        text_kv = (
            torch.ones(1, seq_len, 2, 4),
            torch.full((1, seq_len, 2, 4), 2.0),
        )
        inputs.append((hidden_states, timestep, text_kv))
        outputs.append(
            runner(
                hidden_states=hidden_states,
                timestep=timestep,
                text_kv=text_kv,
            )
        )

    assert not runner.compile_failed
    assert len(runner._compiled_blocks) == 1
    for output, (hidden_states, timestep, text_kv) in zip(outputs, inputs):
        assert torch.equal(
            output,
            _expected_regional_output(hidden_states, timestep, text_kv, num_blocks=1),
        )


def test_regional_hook_preserves_plain_block_dict_and_skips_untargeted_instances(
    monkeypatch,
):
    class _TargetedTransformer(nn.Module):
        _compile_conditions = [
            lambda name, module: (
                name == "blocks.0" and isinstance(module, _ToyRegionalBlock)
            )
        ]

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([_ToyRegionalBlock(), _ToyRegionalBlock()])
            self.standalone = _ToyRegionalBlock()

        def forward(self, hidden_states, timestep):
            for block in self.blocks:
                hidden_states = block(hidden_states, timestep)
            return self.standalone(hidden_states, timestep)

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    transformer = _TargetedTransformer()
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    request = _toy_request()
    hidden_states = torch.ones(1, 4, 8)
    timestep = torch.full((1, 1, 1), 2.0)

    assert runner._regional_target_ids == frozenset({id(transformer.blocks[0])})
    assert "forward" not in vars(transformer.blocks[0])
    assert "forward" not in vars(transformer.blocks[1])
    assert tuple(inspect.signature(transformer.blocks[0].forward).parameters) == (
        "hidden_states",
        "timestep",
        "text_kv",
    )

    output = _run_with_request(
        runner,
        request,
        hidden_states=hidden_states,
        timestep=timestep,
    )

    assert torch.equal(output, hidden_states + timestep * 3)
    assert transformer.blocks[0].execution_modes == [True]
    assert transformer.blocks[1].execution_modes == [False]
    assert transformer.standalone.execution_modes == [False]


def test_regional_hook_no_double_wrap_on_subclass(monkeypatch):
    class _SubBlock(_ToyRegionalBlock):
        pass

    class _SubclassTransformer(nn.Module):
        _compile_conditions = [
            lambda name, module: isinstance(module, _ToyRegionalBlock)
        ]

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([_ToyRegionalBlock(), _SubBlock()])

        def forward(self, hidden_states, timestep):
            for block in self.blocks:
                hidden_states = block(hidden_states, timestep)
            return hidden_states

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    monkeypatch.setenv("SGLANG_TORCH_DYNAMIC_SHAPE", "1")
    transformer = _SubclassTransformer()
    runner = DiffusionCPUCompileRunner(transformer, mode="default")
    request = _toy_request()
    hidden_states = torch.ones(1, 4, 8)
    timestep = torch.full((1, 1, 1), 2.0)

    output = _run_with_request(
        runner,
        request,
        hidden_states=hidden_states,
        timestep=timestep,
    )

    assert torch.equal(output, hidden_states + timestep * 2)
    assert len(transformer.blocks[0].execution_modes) == 1
    assert len(transformer.blocks[1].execution_modes) == 1
    assert transformer.blocks[0].execution_modes == [True]
    assert transformer.blocks[1].execution_modes == [True]
    assert all("forward" not in vars(block) for block in transformer.blocks)


def test_dynamic_dims_generalizes_unknown_dit_arg_names():
    assert _dynamic_dims("img_hidden_states", torch.ones(2, 16, 32)) == (0, 1)
    assert _dynamic_dims("image_rotary_emb", torch.ones(1, 4, 8, 16)) == (0, 2, 3)
    assert _dynamic_dims("scale_vec", torch.ones(2)) == (0,)
