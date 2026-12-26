import ast
import gc
import inspect
import sys
import textwrap
import weakref
from contextlib import contextmanager
from itertools import chain
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.multiprocessing.reductions import StorageWeakRef

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import component_residency_bytes
from sglang.multimodal_gen.runtime.managers.memory_managers import (
    component_manager as component_manager_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    breakdown as host_memory_breakdown,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    host as host_memory_budget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentResidencyManager,
    ComponentUse,
    ResidencyState,
    WarmupPhasePeak,
    build_component_residency_strategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
    MemoryOccupationController,
    _release_device_state,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    strategies as residency_strategies,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    ComponentResidencyError,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    ComponentOffloadStrategy,
    ComponentResidencyStrategy,
    ResidentStrategy,
    SnapshotOffloadStrategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.use_dtype_copies import (
    enter_use_dtype,
    use_dtype_copies_dtype,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    ImageEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.text_encoding import (
    RealtimeTextEncodingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _load_weights_into_module,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser


def _server_args(*, supports_auto_residency=True):
    return SimpleNamespace(
        enable_layerwise_nvtx_marker=False,
        explicit_residency_mode=lambda _: None,
        pipeline_config=SimpleNamespace(
            supports_auto_residency=supports_auto_residency,
        ),
    )


def _residency_pipeline(modules, stages):
    return SimpleNamespace(
        modules=modules, _stage_name_mapping=stages, component_residency_strategies={}
    )


def test_component_offload_releases_preferred_component_after_request():
    strategy = ComponentOffloadStrategy()
    strategy.finish_use = Mock()
    module = torch.nn.Linear(2, 2)
    use = ComponentUse(
        stage_name="TextEncodingStage",
        component_name="text_encoder",
        preferred_ready_after_request=True,
    )
    state = ResidencyState(batch_is_warmup=False)

    strategy.finish_request(module, use, state, preferred=True)

    strategy.finish_use.assert_called_once_with(module, use, state)


def _expects_mapped_component_snapshot() -> bool:
    return (
        current_platform.is_cuda() and not current_platform.device_shares_host_memory()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "host_storage,residency",
    [
        ("pageable", "snapshot-offload"),
        ("pinned", "snapshot-offload"),
        ("mmap", "snapshot-offload"),
        ("mmap", "component-offload"),
    ],
)
@pytest.mark.parametrize("prefetch", [False, True])
def test_snapshot_offload_preserves_host_storage_and_live_buffers(
    tmp_path, monkeypatch, host_storage, residency, prefetch
):
    if residency == "component-offload" and not current_platform.is_cuda():
        pytest.skip("the mapped-weight snapshot in component-offload is CUDA-only")
    monkeypatch.setattr(host_memory_budget, "host_memory_available_bytes", lambda: 0)
    module = torch.nn.Linear(16, 16, bias=False)
    if host_storage == "pinned":
        module.weight.data = module.weight.detach().pin_memory()
    elif host_storage == "mmap":
        checkpoint = str(tmp_path / "model.safetensors")
        save_file(module.state_dict(), checkpoint)
        module.load_state_dict(load_file(checkpoint), assign=True)
    module.register_buffer("counter", torch.zeros((), dtype=torch.int64))
    original_host = module.weight.detach()
    pointer = original_host.data_ptr()
    x = torch.randn(2, 16, device="cuda")
    expected = torch.nn.functional.linear(x, original_host.to("cuda"))
    args = SimpleNamespace(residency_mode=lambda _: residency)
    strategy = build_component_residency_strategy("vae", module, args)
    assert isinstance(strategy, ComponentOffloadStrategy)
    use = ComponentUse("decode", "vae")
    state = ResidencyState()

    original_to = torch.Tensor.to
    weight_d2h = []
    expect_snapshot = (
        residency == "snapshot-offload" or _expects_mapped_component_snapshot()
    )

    def tracked_to(tensor, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        if (
            tensor.device.type == "cuda"
            and isinstance(device, (str, torch.device))
            and torch.device(device).type == "cpu"
            and tensor.numel() == 256
        ):
            weight_d2h.append(tensor.numel())
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", tracked_to)
    for iteration in range(3):
        if prefetch:
            strategy.prefetch_for_use(module, use, state)
        else:
            strategy.prepare_for_use(module, use, state)
        strategy.wait_for_use(module, use, state)
        snapshot = weight_snapshot(module)
        if expect_snapshot:
            assert snapshot["weight"].data_ptr() == pointer
        else:
            assert snapshot is None
        totals = component_residency_bytes(module)
        host_bytes = sum(totals[k] for k in ("host", "host_pinned", "host_mapped"))
        assert host_bytes == (1024 if expect_snapshot else 0)
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
        module.counter.add_(1)
        strategy.finish_use(module, use, state)
        assert module.weight.device.type == "cpu"
        if expect_snapshot:
            assert module.weight.data_ptr() == pointer
        else:
            # Ordinary offload can return before the device-to-host copy finishes.
            torch.cuda.synchronize()
            torch.testing.assert_close(module.weight, original_host, rtol=0, atol=0)
        assert module.counter.item() == iteration + 1
        assert weight_snapshot(module) is None
    assert weight_d2h == ([] if expect_snapshot else [original_host.numel()] * 3)


@pytest.mark.parametrize("free_gib, loads", [(0.5, False), (64, True)])
def test_component_offload_xpu_prefetch_only_when_it_fits(monkeypatch, free_gib, loads):
    # A synchronous XPU prefetch loaded the next component beside the kept one
    # and OOMed LongCat-Image on a 24 GiB card; it must still run when it fits.
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        residency_strategies, "get_local_torch_device", lambda: torch.device("cpu")
    )
    monkeypatch.setattr(
        residency_strategies, "_module_ready_on_local_device", lambda *a, **k: False
    )
    monkeypatch.setattr(
        current_platform,
        "get_available_gpu_memory",
        lambda device_id, empty_cache: free_gib,
    )
    load = Mock()
    monkeypatch.setattr(ComponentOffloadStrategy, "_load_component", load)
    strategy = ComponentOffloadStrategy()
    use = ComponentUse("denoise", "transformer")

    fetched = strategy.prefetch_for_use(torch.nn.Linear(4, 4), use, ResidencyState())

    assert fetched is loads
    assert load.called is loads


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "storage", ["pageable", "pinned", "mixed", "dtype", "shared", "mmap-room"]
)
def test_component_offload_does_not_retain_unbudgeted_host_weights(
    tmp_path, monkeypatch, storage
):
    module = torch.nn.Linear(16, 16)
    if storage in {"mixed", "dtype", "shared", "mmap-room"}:
        checkpoint = str(tmp_path / "model.safetensors")
        save_file(module.state_dict(), checkpoint)
        module.load_state_dict(load_file(checkpoint), assign=True)
    if storage == "mixed":
        module.bias.data = module.bias.detach().clone()
    elif storage == "pinned":
        for parameter in module.parameters():
            parameter.data = parameter.detach().pin_memory()
    monkeypatch.setattr(
        host_memory_budget,
        "host_memory_available_bytes",
        lambda: 32 * 1024**3 if storage == "mmap-room" else 0,
    )
    monkeypatch.setattr(
        current_platform, "device_shares_host_memory", lambda: storage == "shared"
    )
    use = ComponentUse(
        "decode", "vae", target_dtype=torch.bfloat16 if storage == "dtype" else None
    )
    strategy = ComponentOffloadStrategy()
    expected = {name: p.detach().clone() for name, p in module.named_parameters()}
    for _ in range(2):
        strategy.prepare_for_use(module, use, ResidencyState())
        assert weight_snapshot(module) is None
        totals = component_residency_bytes(module)
        assert totals["host"] + totals["host_pinned"] + totals["host_mapped"] == 0
        strategy.finish_use(module, use, ResidencyState())
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(parameter, expected[name].to(parameter.dtype))
        if storage == "shared":
            assert not module.weight.is_pinned()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="the mapped-weight snapshot in component-offload is CUDA-only",
)
def test_mapped_component_reuses_snapshot_mutation_and_sleep_boundaries(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(host_memory_budget, "host_memory_available_bytes", lambda: 0)
    module = torch.nn.Linear(4, 4, bias=False)
    checkpoint = str(tmp_path / "model.safetensors")
    save_file(module.state_dict(), checkpoint)
    module.load_state_dict(load_file(checkpoint), assign=True)
    original = module.weight.detach().clone()
    pointer = module.weight.data_ptr()
    strategy = ComponentOffloadStrategy()
    use = ComponentUse("denoise", "transformer")
    state = ResidencyState()
    strategy.prefetch_for_use(module, use, state)
    strategy.wait_for_use(module, use, state)
    pipeline = SimpleNamespace(modules={"transformer": module})
    pipeline._lora_module = LoRAPipeline._lora_module.__get__(pipeline)
    controller = MemoryOccupationController(pipeline, rank=0, use_fsdp_inference=False)
    expect_snapshot = _expects_mapped_component_snapshot()
    assert (weight_snapshot(module) is not None) == expect_snapshot
    controller._move_modules(["transformer"], "cpu")
    if expect_snapshot:
        assert module.weight.data_ptr() == pointer
    torch.testing.assert_close(module.weight, original, rtol=0, atol=0)
    strategy.prepare_for_use(module, use, state)
    _load_weights_into_module(module, [("weight", torch.full((4, 4), 2.0))])
    strategy.prepare_for_use(module, use, state)
    torch.testing.assert_close(module.weight, torch.full((4, 4), 2.0, device="cuda"))
    with LoRAPipeline._temporarily_disable_offload(
        pipeline, target="transformer", use_module_names_only=True
    ):
        module.weight = torch.nn.Parameter(torch.full((4, 4), 3.0))
    strategy.prepare_for_use(module, use, state)
    assert weight_snapshot(module) is None
    torch.testing.assert_close(module.weight, torch.full((4, 4), 3.0, device="cuda"))
    strategy.finish_use(module, use, state)
    torch.testing.assert_close(
        load_file(checkpoint)["weight"], original, rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_snapshot_offload_refit_and_lora_context_refresh_weights():
    module = torch.nn.Linear(4, 4, bias=False)
    strategy = SnapshotOffloadStrategy()
    use = ComponentUse("denoise", "transformer")
    state = ResidencyState()
    strategy.prefetch_for_use(module, use, state)
    strategy.wait_for_use(module, use, state)
    _load_weights_into_module(module, [("weight", torch.full((4, 4), 2.0))])
    assert module.weight.device.type == "cpu"
    strategy.prepare_for_use(module, use, state)
    torch.testing.assert_close(module.weight, torch.full((4, 4), 2.0, device="cuda"))

    modules = {"transformer": module}
    pipeline = SimpleNamespace(
        modules=modules, _lora_module=lambda name: modules.get(name)
    )
    with LoRAPipeline._temporarily_disable_offload(
        pipeline, target="transformer", use_module_names_only=True
    ):
        # exercise the same weight-mutation boundary as merge and layer replacement
        module.weight = torch.nn.Parameter(torch.full((4, 4), 3.0))
    strategy.prepare_for_use(module, use, state)
    torch.testing.assert_close(module.weight, torch.full((4, 4), 3.0, device="cuda"))
    strategy.finish_use(module, use, state)
    with LoRAPipeline._temporarily_disable_offload(
        pipeline, target="transformer", use_module_names_only=True
    ):
        with torch.no_grad():
            module.weight.sub_(1)
    strategy.prepare_for_use(module, use, state)
    torch.testing.assert_close(module.weight, torch.full((4, 4), 2.0, device="cuda"))
    strategy.finish_use(module, use, state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_snapshot_offload_dtype_tied_storage_and_strategy_rebuild():
    module = torch.nn.Module()
    storage = torch.randn(32, dtype=torch.bfloat16)
    module.register_parameter("a", torch.nn.Parameter(storage[:16]))
    module.register_parameter("b", torch.nn.Parameter(storage[16:]))
    module.register_parameter("tied", module.a)
    strategy = SnapshotOffloadStrategy()
    use = ComponentUse("decode", "vae", target_dtype=torch.bfloat16)
    state = ResidencyState()
    strategy.prepare_for_use(module, use, state)
    assert module.a is module.tied
    rebuilt = SnapshotOffloadStrategy()
    rebuilt.finish_use(module, use, state)
    assert module.a is module.tied
    assert (
        module.a.untyped_storage().data_ptr() == module.b.untyped_storage().data_ptr()
    )
    assert module.a.data_ptr() == storage.data_ptr()
    rebuilt.prepare_for_use(
        module, ComponentUse("decode", "vae", target_dtype=torch.float32), state
    )
    rebuilt.finish_use(module, use, state)
    assert module.a.dtype == torch.float32
    assert module.a is module.tied


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_snapshot_offload_sleep_uses_existing_host_storage():
    module = torch.nn.Linear(4, 4, bias=False)
    host_pointer = module.weight.data_ptr()
    strategy = SnapshotOffloadStrategy()
    use = ComponentUse("denoise", "transformer")
    state = ResidencyState()
    strategy.prepare_for_use(module, use, state)
    pipeline = SimpleNamespace(modules={"transformer": module})
    controller = MemoryOccupationController(pipeline, rank=0, use_fsdp_inference=False)
    controller._move_modules(["transformer"], "cpu")
    assert module.weight.data_ptr() == host_pointer
    assert weight_snapshot(module) is None
    strategy.prepare_for_use(module, use, state)
    strategy.finish_use(module, use, state)
    assert module.weight.data_ptr() == host_pointer


@pytest.mark.parametrize(
    "strategy_cls", [ComponentOffloadStrategy, SnapshotOffloadStrategy]
)
@pytest.mark.parametrize("free_bytes", [None, 8 * 1024**3])
def test_component_offload_keeps_preferred_component_after_warmup(
    monkeypatch, strategy_cls, free_bytes
):
    empty_cache = Mock()
    monkeypatch.setattr(residency_strategies, "_empty_device_cache", empty_cache)
    monkeypatch.setattr(residency_strategies, "_device_free_bytes", lambda: free_bytes)
    monkeypatch.setattr(
        residency_strategies,
        "_module_ready_on_local_device",
        lambda *args, **kwargs: False,
    )
    strategy = strategy_cls()
    strategy.prepare_for_use = Mock()
    strategy.wait_for_use = Mock()
    strategy.finish_use = Mock()
    module = torch.nn.Linear(2, 2)
    use = ComponentUse(
        stage_name="TextEncodingStage",
        component_name="text_encoder",
        preferred_ready_after_request=True,
    )
    state = ResidencyState(batch_is_warmup=True)

    strategy.finish_request(module, use, state, preferred=True)

    strategy.prepare_for_use.assert_called_once_with(module, use, state)
    strategy.wait_for_use.assert_called_once_with(module, use, state)
    strategy.finish_use.assert_not_called()
    empty_cache.assert_not_called()


def test_component_offload_warmup_rechecks_memory_after_releasing_cache(monkeypatch):
    empty_cache = Mock()
    free_bytes = Mock(side_effect=[0, 8 * 1024**3])
    monkeypatch.setattr(residency_strategies, "_empty_device_cache", empty_cache)
    monkeypatch.setattr(residency_strategies, "_device_free_bytes", free_bytes)
    monkeypatch.setattr(
        residency_strategies,
        "_module_ready_on_local_device",
        lambda *args, **kwargs: False,
    )
    strategy = ComponentOffloadStrategy()
    strategy.prepare_for_use = Mock()
    strategy.wait_for_use = Mock()
    strategy.finish_use = Mock()
    module = torch.nn.Linear(2, 2)
    use = ComponentUse("denoise", "transformer")
    state = ResidencyState(batch_is_warmup=True)

    strategy.finish_request(module, use, state, preferred=True)

    empty_cache.assert_called_once_with()
    assert free_bytes.call_count == 2
    strategy.prepare_for_use.assert_called_once_with(module, use, state)
    strategy.wait_for_use.assert_called_once_with(module, use, state)
    strategy.finish_use.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_component_offload_warmup_keeps_ready_component_without_budget_check(
    monkeypatch,
):
    empty_cache = Mock()
    free_bytes = Mock(return_value=0)
    monkeypatch.setattr(residency_strategies, "_empty_device_cache", empty_cache)
    monkeypatch.setattr(residency_strategies, "_device_free_bytes", free_bytes)
    strategy = ComponentOffloadStrategy()
    strategy.prepare_for_use = Mock()
    strategy.wait_for_use = Mock()
    strategy.finish_use = Mock()
    module = torch.nn.Linear(2, 2, device="cuda", dtype=torch.bfloat16)
    use = ComponentUse("denoise", "transformer", target_dtype=torch.bfloat16)
    state = ResidencyState(batch_is_warmup=True)

    strategy.finish_request(module, use, state, preferred=True)

    free_bytes.assert_not_called()
    empty_cache.assert_not_called()
    strategy.prepare_for_use.assert_not_called()
    strategy.wait_for_use.assert_called_once_with(module, use, state)
    strategy.finish_use.assert_not_called()


def test_component_offload_warmup_propagates_non_oom_errors(monkeypatch):
    monkeypatch.setattr(residency_strategies, "_device_free_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(
        residency_strategies,
        "_module_ready_on_local_device",
        lambda *args, **kwargs: False,
    )
    empty_cache = Mock()
    monkeypatch.setattr(residency_strategies, "_empty_device_cache", empty_cache)
    strategy = ComponentOffloadStrategy()
    strategy.prepare_for_use = Mock(side_effect=RuntimeError("invalid dtype"))
    strategy.finish_use = Mock()

    with pytest.raises(RuntimeError, match="invalid dtype"):
        strategy.finish_request(
            torch.nn.Linear(2, 2),
            ComponentUse("denoise", "transformer"),
            ResidencyState(batch_is_warmup=True),
            preferred=True,
        )

    strategy.finish_use.assert_not_called()
    empty_cache.assert_not_called()


@pytest.mark.parametrize(
    "free_bytes, prepare_error",
    [
        (64, None),
        (8 * 1024**3, torch.OutOfMemoryError("CUDA out of memory")),
    ],
    ids=["does-not-fit", "oom"],
)
def test_component_offload_warmup_preload_failure_leaves_component_offloaded(
    monkeypatch, free_bytes, prepare_error
):
    device_module = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=Mock(),
        mem_get_info=lambda: (free_bytes, 16 * 1024**3),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)
    monkeypatch.setattr(
        residency_strategies,
        "_module_ready_on_local_device",
        lambda *args, **kwargs: False,
    )
    strategy = ComponentOffloadStrategy()
    strategy.prepare_for_use = Mock(side_effect=prepare_error)
    strategy.wait_for_use = Mock()
    strategy.finish_use = Mock()
    module = torch.nn.Linear(64, 64)
    use = ComponentUse(
        stage_name="DenoisingStage",
        component_name="transformer",
        preferred_ready_after_request=True,
    )
    state = ResidencyState(batch_is_warmup=True)

    strategy.finish_request(module, use, state, preferred=True)

    assert strategy.prepare_for_use.call_count == (prepare_error is not None)
    strategy.wait_for_use.assert_not_called()
    strategy.finish_use.assert_called_once_with(module, use, state)
    device_module.empty_cache.assert_called_once_with()


def test_component_offload_warmup_preload_sizes_cast_to_target_dtype(monkeypatch):
    """A wider target dtype must count toward the preload budget, not host bytes."""
    module = torch.nn.Linear(64, 64, bias=False).to(dtype=torch.float16)
    host_bytes = sum(tensor.nbytes for tensor in module.parameters())
    cast_bytes = sum(
        tensor.numel() * torch.float32.itemsize for tensor in module.parameters()
    )
    assert cast_bytes == 2 * host_bytes
    # Enough free memory for the host copy + margin, but not for the cast copy.
    free_bytes = host_bytes + (1 * 1024**3) + 1
    device_module = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=Mock(),
        mem_get_info=lambda: (free_bytes, 16 * 1024**3),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)
    monkeypatch.setattr(
        residency_strategies,
        "_module_ready_on_local_device",
        lambda *args, **kwargs: False,
    )
    strategy = ComponentOffloadStrategy()
    strategy.prepare_for_use = Mock()
    strategy.wait_for_use = Mock()
    strategy.finish_use = Mock()
    use = ComponentUse(
        stage_name="DenoisingStage",
        component_name="transformer",
        preferred_ready_after_request=True,
        target_dtype=torch.float32,
    )
    state = ResidencyState(batch_is_warmup=True)

    strategy.finish_request(module, use, state, preferred=True)

    strategy.prepare_for_use.assert_not_called()
    strategy.finish_use.assert_called_once_with(module, use, state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "strategy_cls", [ComponentOffloadStrategy, SnapshotOffloadStrategy]
)
@pytest.mark.parametrize("root_parameter", [False, True])
def test_component_offload_warmup_preload_partial_oom_moves_module_to_cpu(
    monkeypatch, strategy_cls, root_parameter
):
    strategy = strategy_cls()
    module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    module[0].register_buffer("counter", torch.ones((), dtype=torch.int64))
    if root_parameter:
        module.register_parameter("root", torch.nn.Parameter(torch.zeros(1)))
    expected = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    use = ComponentUse(
        stage_name="DenoisingStage",
        component_name="transformer",
        preferred_ready_after_request=True,
    )
    state = ResidencyState(batch_is_warmup=True)

    # Module.to visits children before parent parameters; parameters() does not
    failing_tensor = module.root if root_parameter else module[1].bias
    original_to = torch.Tensor.to

    def fail_partial_move(tensor, *args, **kwargs):
        if tensor is failing_tensor and torch.device(args[0]).type == "cuda":
            assert module[0].weight.device.type == "cuda"
            assert module[0].counter.device.type == "cuda"
            raise torch.OutOfMemoryError("CUDA out of memory")
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fail_partial_move)

    strategy.finish_request(module, use, state, preferred=True)

    for name, tensor in module.state_dict().items():
        assert tensor.device.type == "cpu", name
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)

    monkeypatch.setattr(torch.Tensor, "to", original_to)
    state.batch_is_warmup = False
    x = torch.randn(2, 4)
    expected_output = module(x)
    strategy.prepare_for_use(module, use, state)
    strategy.wait_for_use(module, use, state)
    torch.testing.assert_close(module(x.cuda()).cpu(), expected_output)
    strategy.finish_request(module, use, state, preferred=False)
    assert all(tensor.device.type == "cpu" for tensor in module.state_dict().values())


class _OutOfMemoryOnFirstMove(torch.nn.Linear):
    def __init__(self, before_failure=None) -> None:
        super().__init__(4, 4)
        self.failures_left = 1
        self.before_failure = before_failure
        # builds what the move raises; Ctrl-C reaches the same loop
        self.error = lambda: torch.OutOfMemoryError("CUDA out of memory")

    def _apply(self, fn, recurse=True):
        if self.failures_left:
            self.failures_left -= 1
            if self.before_failure is not None:
                self.before_failure()
            # stands for the device copy a failing Module._apply frame holds
            in_frame = torch.ones(1)
            self.frame_local = weakref.ref(in_frame)
            raise self.error()
        return super()._apply(fn, recurse)


def _partially_movable_module() -> torch.nn.Module:
    # the first child moves before the failure and carries a buffer and a tied weight
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 4), _OutOfMemoryOnFirstMove(), torch.nn.Linear(4, 4)
    )
    module[0].register_buffer("scale", torch.ones(4))
    module[2].weight = module[0].weight
    return module


def _tensor_refs(module: torch.nn.Module) -> list[tuple]:
    return [
        (owner, tensors, name, tensor, tensor.data_ptr())
        for owner in module.modules()
        for tensors in (owner._parameters, owner._buffers)
        for name, tensor in tensors.items()
        if tensor is not None
    ]


def _assert_points_at_original_tensors(refs: list[tuple]) -> None:
    for owner, tensors, name, tensor, data_ptr in refs:
        assert tensors[name] is tensor, name
        assert tensor.device.type == "cpu", name
        assert tensor.data_ptr() == data_ptr, name


def _assert_whole_module_on(module: torch.nn.Module, device: torch.device) -> None:
    assert {
        tensor.device for tensor in chain(module.parameters(), module.buffers())
    } == {device}


def _test_device(name: str) -> torch.device:
    if name == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    if name == "mps":
        return torch.device("mps", 0)
    return torch.device(name)


_requires_accelerator = pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="requires an accelerator",
)

# meta replaces each Parameter on a move; CUDA and MPS set .data on it instead
_ROLLBACK_DEVICES = [
    "meta",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="requires MPS"
        ),
    ),
]


@pytest.mark.parametrize("device_name", _ROLLBACK_DEVICES)
@pytest.mark.parametrize(
    "strategy_cls",
    [ResidentStrategy, ComponentOffloadStrategy, SnapshotOffloadStrategy],
)
def test_failed_device_move_points_back_at_original_tensors(
    monkeypatch, strategy_cls, device_name
):
    """A move that fails partway must leave every tensor on its original host storage,
    since readiness checks read one tensor and would take a split module for loaded."""
    device = _test_device(device_name)
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    # GB10 and Jetson take the shared-pool path, which marks instead of pointing back
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    module = _partially_movable_module()
    refs = _tensor_refs(module)
    use = ComponentUse("TextEncodingStage", "text_encoder")
    strategy = strategy_cls()

    with pytest.raises(torch.OutOfMemoryError) as raised:
        strategy.prepare_for_use(module, use, ResidencyState())

    # the executor runs finish_request while the error is still alive
    assert raised.value is not None and module[1].frame_local() is None
    _assert_points_at_original_tensors(refs)
    assert module[2].weight is module[0].weight
    if strategy_cls is SnapshotOffloadStrategy:
        snapshot = weight_snapshot(module)
        assert {name: tensor.data_ptr() for name, tensor in snapshot.items()} == {
            name: parameter.data_ptr() for name, parameter in module.named_parameters()
        }
    strategy.prepare_for_use(module, use, ResidencyState())
    _assert_whole_module_on(module, device)


@pytest.mark.parametrize(
    "strategy_cls", [ComponentOffloadStrategy, SnapshotOffloadStrategy]
)
def test_warmup_preload_after_partial_device_oom_loads_the_whole_module(
    monkeypatch, strategy_cls
):
    """After a partial OOM, the warmup preload and the next use must load every tensor."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    module = _partially_movable_module()
    use = ComponentUse(
        "TextEncodingStage", "text_encoder", preferred_ready_after_request=True
    )
    state = ResidencyState(batch_is_warmup=True)
    strategy = strategy_cls()

    with pytest.raises(torch.OutOfMemoryError):
        strategy.prepare_for_use(module, use, state)
    strategy.finish_request(module, use, state, preferred=True)
    strategy.prepare_for_use(module, use, state)

    _assert_whole_module_on(module, device)


@pytest.mark.parametrize(
    "fits, shared_pool",
    [
        (True, False),
        (False, False),
        (True, True),
        # meta tensors cannot go back to the host
        pytest.param(False, True, marks=_requires_accelerator),
    ],
)
def test_next_use_after_a_failed_begin_use_and_warmup_cleanup_loads_everything(
    monkeypatch, fits, shared_pool
):
    """begin_use raises, the executor's finally runs finish_request on a warmup batch, and
    whether the preload fits or falls back to finish_use the next use loads every tensor."""
    device = (
        _test_device("cuda" if torch.cuda.is_available() else "mps")
        if shared_pool and not fits
        else torch.device("meta")
    )
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(
        current_platform, "device_shares_host_memory", lambda: shared_pool
    )
    monkeypatch.setattr(
        residency_strategies, "_device_free_bytes", lambda: 1 << 40 if fits else 0
    )
    module = _partially_movable_module()
    use = ComponentUse(
        "TextEncodingStage", "text_encoder", preferred_ready_after_request=True
    )
    stage = _Stage(use)
    pipeline = _residency_pipeline({"text_encoder": module}, {"stage": stage})
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    strategy = ComponentOffloadStrategy()
    manager.strategy_for = lambda component_name, module: strategy

    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)
    with pytest.raises(torch.OutOfMemoryError):
        manager.begin_use(use, module=module)
    manager.finish_request()
    manager.begin_request([stage], SimpleNamespace(is_warmup=False), server_args)
    manager.begin_use(use, module=module)

    _assert_whole_module_on(module, device)


def test_shared_pool_move_frees_host_tensors_as_they_go_and_marks_a_partial_move(
    monkeypatch,
):
    """Where host and device share one pool, holding the host originals until the move
    returns would double the load peak; a failed move instead stays split and marked."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: True)
    moved_first = torch.nn.Linear(4, 4)
    moved_first.register_buffer("scale", torch.ones(4))
    host_storages = [
        StorageWeakRef(tensor.untyped_storage())
        for tensor in chain(moved_first.parameters(), moved_first.buffers())
    ]
    freed_before_failure = []

    def check_host_storages():
        gc.collect()
        freed_before_failure.extend(storage.expired() for storage in host_storages)

    # the reference tensor moves first; meta replaces each Parameter, so the one the
    # readiness check holds stays alive and is left out of host_storages
    module = torch.nn.Sequential(
        torch.nn.Linear(1, 1),
        moved_first,
        _OutOfMemoryOnFirstMove(check_host_storages),
        torch.nn.Linear(4, 4),
    )
    use = ComponentUse("TextEncodingStage", "text_encoder")
    strategy = ComponentOffloadStrategy()

    with pytest.raises(torch.OutOfMemoryError) as raised:
        strategy.prepare_for_use(module, use, ResidencyState())

    assert raised.value is not None and module[2].frame_local() is None
    assert freed_before_failure == [True, True, True]
    assert module[0].weight.device == device
    assert residency_strategies._PARTIAL_MOVE_ATTR in module.__dict__
    assert not residency_strategies._module_ready_on_local_device(module)


def _fail_a_shared_pool_move(monkeypatch, device):
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: True)
    module = _partially_movable_module()
    use = ComponentUse("TextEncodingStage", "text_encoder")
    strategy = ComponentOffloadStrategy()
    with pytest.raises(torch.OutOfMemoryError):
        strategy.prepare_for_use(module, use, ResidencyState())
    assert residency_strategies._PARTIAL_MOVE_ATTR in module.__dict__
    return module, strategy, use


def _record_moves_to(monkeypatch, module, device) -> list:
    moves = []
    to = module.to

    def record(*args, **kwargs):
        if torch.device(args[0]) == device:
            moves.append(args)
        return to(*args, **kwargs)

    monkeypatch.setattr(module, "to", record)
    return moves


def test_first_whole_move_clears_the_partial_move_mark(monkeypatch):
    """Once a whole move succeeds, the one-tensor fast path must apply again;
    a mark left behind would move the whole module again on every later use."""
    device = torch.device("meta")
    module, strategy, use = _fail_a_shared_pool_move(monkeypatch, device)
    moves = _record_moves_to(monkeypatch, module, device)

    strategy.prepare_for_use(module, use, ResidencyState())
    assert residency_strategies._PARTIAL_MOVE_ATTR not in module.__dict__
    assert residency_strategies._module_ready_on_local_device(module)
    strategy.prepare_for_use(module, use, ResidencyState())

    assert len(moves) == 1
    _assert_whole_module_on(module, device)


@_requires_accelerator
def test_finish_use_after_a_partial_move_clears_the_mark(monkeypatch):
    """When warmup finds a partly moved module does not fit and offloads it, the mark must
    go with it; the next use then loads the module once and later uses take the fast path."""
    device = _test_device("cuda" if torch.cuda.is_available() else "mps")
    module, strategy, use = _fail_a_shared_pool_move(monkeypatch, device)
    monkeypatch.setattr(residency_strategies, "_device_free_bytes", lambda: 0)
    moves = _record_moves_to(monkeypatch, module, device)

    strategy.finish_request(
        module, use, ResidencyState(batch_is_warmup=True), preferred=True
    )
    _assert_whole_module_on(module, torch.device("cpu"))
    assert residency_strategies._PARTIAL_MOVE_ATTR not in module.__dict__
    strategy.prepare_for_use(module, use, ResidencyState())
    strategy.prepare_for_use(module, use, ResidencyState())

    assert len(moves) == 1
    _assert_whole_module_on(module, device)


@pytest.mark.parametrize(
    "in_between, device_name",
    [
        ("nothing", "cpu"),
        ("use", "cpu"),
        ("finish_use and use", "cpu"),
        ("failed use and use", "cpu"),
        # only a real host/device split lets a failed move point everything back
        pytest.param(
            "finish_use, failed use and use", "accelerator", marks=_requires_accelerator
        ),
    ],
)
def test_failed_on_device_cast_is_not_taken_for_ready(
    monkeypatch, in_between, device_name
):
    """Tensors already on the device are cast in place and cannot be pointed back, so a cast
    that fails partway must not pass the one-tensor check, even after uses (or failed uses)
    that move the module without that dtype; the retry is bit-exact."""
    if device_name == "accelerator":
        device = _test_device("cuda" if torch.cuda.is_available() else "mps")
    else:
        device = torch.device(device_name)
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 4), _OutOfMemoryOnFirstMove(), torch.nn.Linear(4, 4)
    )
    expected = {
        name: tensor.detach().to(torch.bfloat16)
        for name, tensor in module.state_dict().items()
    }
    module[1].failures_left = 0
    module.to(device)
    module[1].failures_left = 1
    use = ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.bfloat16)
    use_without_dtype = ComponentUse("TextEncodingStage", "text_encoder")
    strategy = ComponentOffloadStrategy()

    with pytest.raises(torch.OutOfMemoryError):
        strategy.prepare_for_use(module, use, ResidencyState())
    if in_between.startswith("finish_use"):
        strategy.finish_use(module, use, ResidencyState())
    if "failed use" in in_between:
        module[1].failures_left = 1
        with pytest.raises(torch.OutOfMemoryError):
            strategy.prepare_for_use(module, use_without_dtype, ResidencyState())
        assert (
            module.__dict__[residency_strategies._PARTIAL_MOVE_ATTR] is torch.bfloat16
        )
    if in_between.endswith("use"):
        strategy.prepare_for_use(module, use_without_dtype, ResidencyState())

    assert {tensor.dtype for tensor in module.parameters()} == {
        torch.bfloat16,
        torch.float32,
    }
    assert not residency_strategies._module_ready_on_local_device(
        module, dtype=torch.bfloat16
    )
    strategy.prepare_for_use(module, use, ResidencyState())
    for name, tensor in module.state_dict().items():
        assert torch.equal(tensor.cpu(), expected[name]), name


def test_failed_cast_of_a_module_keeping_a_host_buffer_is_marked(monkeypatch):
    """A module on the device may keep a buffer on the host on purpose; its cast does not
    look for host tensors to point back, so a failure after that buffer moved must still
    leave the module marked, not ready, and loaded whole by the next use."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    scans = []
    scan = residency_strategies._original_tensors

    def record_scan(*args, **kwargs):
        scans.append(args)
        return scan(*args, **kwargs)

    monkeypatch.setattr(residency_strategies, "_original_tensors", record_scan)
    failing = _OutOfMemoryOnFirstMove()
    failing.failures_left = 0
    module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Module(), failing)
    module.to(device)
    failing.failures_left = 1
    module[1].register_buffer("freqs", torch.ones(4))
    use = ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.bfloat16)
    strategy = ResidentStrategy()

    with pytest.raises(torch.OutOfMemoryError):
        strategy.prepare_for_use(module, use, ResidencyState())

    assert scans == []
    assert residency_strategies._PARTIAL_MOVE_ATTR in module.__dict__
    assert not residency_strategies._module_ready_on_local_device(
        module, dtype=torch.bfloat16
    )
    strategy.prepare_for_use(module, use, ResidencyState())
    assert len(scans) == 1
    _assert_whole_module_on(module, device)
    assert {
        tensor.dtype for tensor in chain(module.parameters(), module.buffers())
    } == {torch.bfloat16}
    assert residency_strategies._PARTIAL_MOVE_ATTR not in module.__dict__


def test_same_device_treats_a_missing_index_as_the_current_device(monkeypatch):
    """The MPS platform names its device without an index while tensors on it report
    mps:0; telling them apart makes the rollback hold tensors cast on the device."""
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    same_device = residency_strategies._same_device
    assert same_device(torch.device("mps"), torch.device("mps", 0))
    assert same_device(torch.device("mps", 0), torch.device("mps"))
    assert same_device(torch.device("meta"), torch.device("meta"))
    assert not same_device(torch.device("mps"), torch.device("mps", 1))
    assert not same_device(torch.device("cuda", 0), torch.device("cuda", 1))
    assert not same_device(torch.device("cpu"), torch.device("meta"))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_on_device_cast_does_not_hold_pre_cast_tensors(monkeypatch):
    """The MPS platform names its device without an index, so tensors already on it must
    still be recognized and freed one by one while they are cast, as without rollback."""
    monkeypatch.setattr(
        residency_strategies, "get_local_torch_device", lambda: torch.device("mps")
    )
    cast_first = torch.nn.Linear(256, 256).to("mps")
    pre_cast = [
        StorageWeakRef(tensor.untyped_storage()) for tensor in cast_first.parameters()
    ]
    freed_while_casting = []

    def check_pre_cast_storages():
        torch.mps.synchronize()
        gc.collect()
        freed_while_casting.extend(storage.expired() for storage in pre_cast)

    module = torch.nn.Sequential(
        cast_first, _OutOfMemoryOnFirstMove(check_pre_cast_storages)
    )
    module[1].failures_left = 0
    module.to("mps")
    module[1].failures_left = 1

    with pytest.raises(torch.OutOfMemoryError):
        ResidentStrategy().prepare_for_use(
            module,
            ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.half),
            ResidencyState(),
        )

    assert freed_while_casting == [True, True]


@_requires_accelerator
def test_failed_device_move_copies_swapped_parameters_back_to_the_host(monkeypatch):
    """Setting .data back on a wrapper-subclass parameter can leave its inner tensors on
    the device without raising, so such a module must be copied back instead."""
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("mps", 0)
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    from torch.testing._internal.two_tensor import TwoTensor

    module = _partially_movable_module()
    weight = module[0].weight.detach()
    module[0].weight = torch.nn.Parameter(TwoTensor(weight.clone(), weight.clone()))

    with pytest.raises(torch.OutOfMemoryError):
        ResidentStrategy().prepare_for_use(
            module, ComponentUse("TextEncodingStage", "text_encoder"), ResidencyState()
        )

    assert {module[0].weight.a.device.type, module[0].weight.b.device.type} == {"cpu"}
    assert {tensor.device.type for tensor in module.parameters()} == {"cpu"}


@pytest.mark.parametrize("wait_fails", [False, True])
@pytest.mark.parametrize("shared_pool", [False, True])
def test_failed_prefetch_waits_for_its_stream_before_dropping_device_copies(
    monkeypatch, shared_pool, wait_fails
):
    """Copies queued on the prefetch stream write the device tensors a failed prefetch
    drops, or, on a shared pool, the only copy later reads on the default stream use,
    so that stream must finish before the error leaves the prefetch. A wait that fails
    itself (an async CUDA error, Ctrl-C) must still leave the module pointed back and
    marked without touching the device again; either way the next use loads it whole."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "device_shares_host_memory", lambda: shared_pool
    )
    module = _partially_movable_module()
    refs = _tensor_refs(module)
    devices_at_sync = []
    default_stream, prefetch_stream = Mock(), Mock()

    def synchronize():
        devices_at_sync.append(module[0].weight.device)
        if wait_fails:
            raise KeyboardInterrupt

    prefetch_stream.synchronize.side_effect = synchronize
    streams = [default_stream]

    @contextmanager
    def use_stream(stream):
        streams.append(stream)
        try:
            yield
        finally:
            streams.pop()

    device_module = SimpleNamespace(
        Stream=lambda device: prefetch_stream,
        stream=use_stream,
        current_stream=lambda: streams[-1],
        Event=Mock,
        empty_cache=Mock(),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda *args: device_module)
    strategy = ComponentOffloadStrategy()
    # an event left by an earlier prefetch no longer describes this load
    strategy._ready_events["text_encoder"] = Mock()

    use = ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.bfloat16)

    with pytest.raises(
        KeyboardInterrupt if wait_fails else torch.OutOfMemoryError
    ) as e:
        strategy.prefetch_for_use(module, use, ResidencyState())

    if wait_fails:
        assert isinstance(e.value.__context__, torch.OutOfMemoryError)
    assert devices_at_sync == [device]
    default_stream.synchronize.assert_not_called()
    if not shared_pool:
        _assert_points_at_original_tensors(refs)
    # a rollback that completed leaves no mark; a cut-short one leaves it conservatively
    marked = residency_strategies._PARTIAL_MOVE_ATTR in module.__dict__
    assert marked is (shared_pool or wait_fails)
    assert device_module.empty_cache.called is not (shared_pool or wait_fails)
    assert strategy._ready_events == {}

    moves = _record_moves_to(monkeypatch, module, device)
    strategy.prepare_for_use(module, use, ResidencyState())
    assert len(moves) == 1
    _assert_whole_module_on(module, device)
    assert {
        tensor.dtype for tensor in chain(module.parameters(), module.buffers())
    } == {torch.bfloat16}
    assert residency_strategies._PARTIAL_MOVE_ATTR not in module.__dict__


def test_the_mark_set_before_a_wait_keeps_a_pending_cast(monkeypatch):
    """The mark a failed move sets before waiting takes the dtype of the cast that is
    still pending, so it must not overwrite the dtype an earlier failure recorded.
    Overwritten with None, it is cleared by the next move without a dtype, and the next
    use of the cast's dtype takes the one-tensor early return while the module still
    mixes that dtype with the one the failed cast started from."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    stream = Mock()
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda *args: SimpleNamespace(
            current_stream=lambda: stream, empty_cache=Mock()
        ),
    )
    failing = _OutOfMemoryOnFirstMove()
    failing.failures_left = 0
    module = torch.nn.Sequential(torch.nn.Linear(4, 4), failing, torch.nn.Linear(4, 4))
    module.to(device)
    use = ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.bfloat16)
    use_without_dtype = ComponentUse("TextEncodingStage", "text_encoder")
    strategy = ResidentStrategy()
    mark = residency_strategies._PARTIAL_MOVE_ATTR

    failing.failures_left = 1
    with pytest.raises(torch.OutOfMemoryError):
        strategy.prepare_for_use(module, use, ResidencyState())
    assert module.__dict__[mark] is torch.bfloat16

    failing.failures_left = 1
    stream.synchronize.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        strategy.prepare_for_use(module, use_without_dtype, ResidencyState())
    assert module.__dict__[mark] is torch.bfloat16

    stream.synchronize.side_effect = None
    strategy.prepare_for_use(module, use_without_dtype, ResidencyState())
    assert module.__dict__[mark] is torch.bfloat16

    strategy.prepare_for_use(module, use, ResidencyState())
    assert {
        tensor.dtype for tensor in chain(module.parameters(), module.buffers())
    } == {torch.bfloat16}
    assert mark not in module.__dict__


def test_the_mark_is_set_before_the_frames_are_cleared(monkeypatch):
    """traceback.clear_frames lets through anything but a RuntimeError: it drops each
    frame's locals, so a tensor's __del__ or a signal can leave it partway. Marking
    after it would leave a module with tensors on the device and nothing saying so,
    which the one-tensor readiness check reads as loaded."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)

    def interrupted_clear_frames(_traceback):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        residency_strategies.traceback, "clear_frames", interrupted_clear_frames
    )
    module = _partially_movable_module()
    use = ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.bfloat16)

    with pytest.raises(KeyboardInterrupt):
        ResidentStrategy().prepare_for_use(module, use, ResidencyState())

    monkeypatch.undo()
    assert module.__dict__[residency_strategies._PARTIAL_MOVE_ATTR] is torch.bfloat16
    assert module[0].weight.device == device
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    assert not residency_strategies._module_ready_on_local_device(
        module, dtype=torch.bfloat16
    )


def test_the_mark_is_kept_through_the_final_placement_scan(monkeypatch):
    """When a failed shared-pool move leaves tensors on the device, the conservative
    mark must stay in place while the tail scans placement. Popping it before checking
    would expose an unmarked split module if that scan is interrupted, letting the next
    use take the one-tensor fast path and leave the rest on the host."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: True)
    real_same_device = residency_strategies._same_device

    def interrupted_same_device(_device, _other):
        raise KeyboardInterrupt

    monkeypatch.setattr(residency_strategies, "_same_device", interrupted_same_device)
    module = _partially_movable_module()
    module[2].register_buffer("tail_scale", torch.ones(4))
    use = ComponentUse("TextEncodingStage", "text_encoder", target_dtype=torch.bfloat16)
    strategy = ComponentOffloadStrategy()

    with pytest.raises(KeyboardInterrupt) as raised:
        strategy.prepare_for_use(module, use, ResidencyState())

    assert isinstance(raised.value.__context__, torch.OutOfMemoryError)
    monkeypatch.setattr(residency_strategies, "_same_device", real_same_device)
    assert module[0].weight.device == device
    assert module[1].weight.device.type == "cpu"
    assert module[2].tail_scale.device.type == "cpu"
    assert module.__dict__[residency_strategies._PARTIAL_MOVE_ATTR] is torch.bfloat16
    assert not residency_strategies._module_ready_on_local_device(
        module, dtype=torch.bfloat16
    )

    moves = _record_moves_to(monkeypatch, module, device)
    strategy.prepare_for_use(module, use, ResidencyState())
    assert len(moves) == 1
    _assert_whole_module_on(module, device)
    assert {
        tensor.dtype for tensor in chain(module.parameters(), module.buffers())
    } == {torch.bfloat16}
    assert residency_strategies._PARTIAL_MOVE_ATTR not in module.__dict__
    assert residency_strategies._module_ready_on_local_device(
        module, dtype=torch.bfloat16
    )


def test_a_buffer_left_on_the_device_keeps_the_mark(monkeypatch):
    """A buffer that was already on the device is not recorded and not pointed back, so
    a module whose parameters all went back still has state there and stays marked."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    module = _partially_movable_module()
    module[0].scale = module[0].scale.to(device)
    refs = _tensor_refs(module)
    use = ComponentUse("TextEncodingStage", "text_encoder")

    with pytest.raises(torch.OutOfMemoryError):
        ResidentStrategy().prepare_for_use(module, use, ResidencyState())

    assert {tensor.device.type for tensor in module.parameters()} == {"cpu"}
    _assert_points_at_original_tensors(
        [ref for ref in refs if ref[3] is not module[0].scale]
    )
    assert module[0].scale.device == device
    assert residency_strategies._PARTIAL_MOVE_ATTR in module.__dict__


def test_a_new_pending_cast_replaces_the_one_a_failure_left(monkeypatch):
    """The mark names the cast the module is waiting for, so a second failed cast that
    leaves it on the device replaces the dtype of the first; keeping the older one
    would let a use in the newer dtype take the early return on a mixed module."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    failing = _OutOfMemoryOnFirstMove()
    failing.failures_left = 0
    module = torch.nn.Sequential(torch.nn.Linear(4, 4), failing, torch.nn.Linear(4, 4))
    module.to(device)
    strategy = ResidentStrategy()
    mark = residency_strategies._PARTIAL_MOVE_ATTR

    for dtype in (torch.bfloat16, torch.float16):
        failing.failures_left = 1
        with pytest.raises(torch.OutOfMemoryError):
            strategy.prepare_for_use(
                module,
                ComponentUse("TextEncodingStage", "text_encoder", target_dtype=dtype),
                ResidencyState(),
            )
        assert module.__dict__[mark] is dtype


@pytest.mark.parametrize("shared_pool", [False, True])
def test_a_move_interrupted_by_ctrl_c_is_undone_like_any_other_failure(
    monkeypatch, shared_pool
):
    """Module._apply moves the parameters in a Python loop, so Ctrl-C lands inside the
    move. KeyboardInterrupt does not derive from Exception, and letting one past the
    failure path would leave the module split between host and device with nothing
    saying so, and the frames of that loop holding a device copy."""
    device = torch.device("meta")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(
        current_platform, "device_shares_host_memory", lambda: shared_pool
    )
    module = _partially_movable_module()
    module[1].error = KeyboardInterrupt
    refs = _tensor_refs(module)

    with pytest.raises(KeyboardInterrupt) as raised:
        ComponentOffloadStrategy().prepare_for_use(
            module, ComponentUse("TextEncodingStage", "text_encoder"), ResidencyState()
        )

    assert raised.value is not None and module[1].frame_local() is None
    mark = residency_strategies._PARTIAL_MOVE_ATTR
    if shared_pool:
        assert module[0].weight.device == device
        assert mark in module.__dict__
    else:
        _assert_points_at_original_tensors(refs)
        assert mark not in module.__dict__


@_requires_accelerator
def test_a_failed_wait_leaves_an_unpointable_module_on_the_device(monkeypatch):
    """Parameters that cannot be pointed back are copied to the host instead, which the
    device that just failed the wait may not be able to serve; that fallback and the
    cache flush are both skipped there, leaving the moved part on the device and marked."""
    device = _test_device("cuda" if torch.cuda.is_available() else "mps")
    monkeypatch.setattr(residency_strategies, "get_local_torch_device", lambda: device)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    stream, empty_cache = Mock(), Mock()
    stream.synchronize.side_effect = KeyboardInterrupt
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda *args: SimpleNamespace(
            current_stream=lambda: stream, empty_cache=empty_cache
        ),
    )
    from torch.testing._internal.two_tensor import TwoTensor

    module = _partially_movable_module()
    weight = module[0].weight.detach()
    module[0].weight = torch.nn.Parameter(TwoTensor(weight.clone(), weight.clone()))

    with pytest.raises(KeyboardInterrupt):
        ResidentStrategy().prepare_for_use(
            module, ComponentUse("TextEncodingStage", "text_encoder"), ResidencyState()
        )

    assert {module[0].weight.a.device.type, module[0].weight.b.device.type} == {
        device.type
    }
    assert residency_strategies._PARTIAL_MOVE_ATTR in module.__dict__
    empty_cache.assert_not_called()


def test_request_tail_uses_dynamic_component_instance():
    pipeline = _residency_pipeline({}, {})
    manager = ComponentResidencyManager(
        pipeline,
        _server_args(),
    )
    strategy = Mock()
    strategy.prefetch_for_use.return_value = False
    manager.strategy_for = Mock(return_value=strategy)
    module = torch.nn.Linear(2, 2)
    use = ComponentUse("DynamicStage", "dynamic_encoder")

    manager.ensure_ready(use, module=module)
    manager.finish_request()

    strategy.finish_request.assert_called_once_with(
        module, use, manager.state, preferred=False
    )


def test_host_memory_debug_report_runs_at_the_request_tail(monkeypatch):
    """With SGLANG_DIFFUSION_DEBUG_HOST_MEMORY set on a device that shares host
    memory, the request tail reports the pipeline's components; the report must
    not fail a request whose forward already finished."""
    pipeline = _residency_pipeline({"encoder": torch.nn.Linear(2, 2)}, {})
    manager = ComponentResidencyManager(pipeline, _server_args())
    # The report walks every live object; a proxy to a collected object is one of them.
    referent = torch.nn.Identity()
    dead_proxy = weakref.proxy(referent)
    del referent
    reports = []
    real_report = host_memory_breakdown.log_host_memory_breakdown

    def report(modules, *, label):
        reports.append((modules, label))
        real_report(modules, label=label)

    monkeypatch.setenv("SGLANG_DIFFUSION_DEBUG_HOST_MEMORY", "1")
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: True)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda: SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None),
    )
    monkeypatch.setattr(host_memory_breakdown, "log_host_memory_breakdown", report)

    manager.finish_request()
    manager.finish_request()

    assert reports == [
        (pipeline.modules, "after request 1"),
        (pipeline.modules, "after request 2"),
    ]
    # The per-mapping tensor count walks the same objects.
    count, _ = host_memory_breakdown._tensor_ptrs_inside(0, 1 << 62)
    assert count >= 1
    del dead_proxy


def test_strategy_cache_replaces_stale_component_instance():
    server_args = SimpleNamespace(
        enable_layerwise_nvtx_marker=False,
        residency_mode=lambda _component_name: "resident",
    )
    pipeline = _residency_pipeline({}, {})
    manager = ComponentResidencyManager(pipeline, server_args)
    first_module = torch.nn.Linear(2, 2)
    second_module = torch.nn.Linear(2, 2)

    first_strategy = manager.strategy_for("transformer", first_module)
    second_strategy = manager.strategy_for("transformer", second_module)

    assert isinstance(first_strategy, ResidentStrategy)
    assert isinstance(second_strategy, ResidentStrategy)
    assert first_strategy is not second_strategy
    assert manager._strategy_cache["transformer"][0] is second_module


def test_forget_module_clears_active_manager_references():
    pipeline = _residency_pipeline({}, {})
    manager = ComponentResidencyManager(
        pipeline,
        SimpleNamespace(enable_layerwise_nvtx_marker=False),
    )
    module = torch.nn.Linear(2, 2)
    use = ComponentUse("stage", "transformer")
    manager._active_use = use
    manager._active_use_module = module
    manager.state.current_use = use
    manager._uses_seen["transformer"] = use
    manager._modules_seen["transformer"] = module
    manager._prefetched_use_keys.add(("stage", "transformer", None))

    manager.forget_module(module)

    assert manager._active_use is None
    assert manager._active_use_module is None
    assert manager.state.current_use is None
    assert "transformer" not in manager._uses_seen
    assert "transformer" not in manager._modules_seen
    assert manager._prefetched_use_keys == set()


def test_group_warmup_state_requires_every_batch_to_be_warmup():
    pipeline = _residency_pipeline({}, {})
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)

    manager.begin_request(
        [],
        [
            SimpleNamespace(is_warmup=True),
            SimpleNamespace(is_warmup=False),
        ],
        server_args,
    )

    assert manager.state.batch_is_warmup is False


class _Stage:
    def __init__(self, *uses: ComponentUse):
        self.uses = list(uses)

    def component_uses(self, server_args, stage_name=None):
        return self.uses


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("hint", ["preferred", "fallback", "keep"])
@pytest.mark.parametrize(
    "component_name, cli_args, explicit_mode",
    [
        ("text_encoder_2", [], None),
        ("text_encoder_2", ["--component-residency", "vae=component-offload"], None),
        ("text_encoder_2", ["--cpu-offload-components", "vae"], None),
        (
            "text_encoder_2",
            ["--component-residency", "text_encoder_2=component-offload"],
            "component-offload",
        ),
        (
            "text_encoder_2",
            ["--component-residency", "text_encoder=component-offload"],
            "component-offload",
        ),
        (
            "text_encoder_2",
            ["--component-residency", "all=component-offload"],
            "component-offload",
        ),
        pytest.param(
            "text_encoder_2",
            ["--component-residency", "text_encoder=snapshot-offload"],
            "snapshot-offload",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="snapshot-offload requires CUDA"
            ),
        ),
        ("text_encoder_2", ["--text-encoder-cpu-offload", "true"], "component-offload"),
        ("text_encoder_2", ["--text-encoder-cpu-offload", "false"], "resident"),
        (
            "text_encoder_2",
            ["--cpu-offload-components", "text_encoder"],
            "component-offload",
        ),
        (
            "text_encoder_2",
            ["--component-residency", "all=component-offload", "text_encoder=resident"],
            "resident",
        ),
        (
            "text_encoder_2",
            [
                "--component-residency",
                "text_encoder=component-offload",
                "text_encoder_2=resident",
            ],
            "resident",
        ),
        (
            "aux_encoder",
            ["--component-residency", "aux_encoder=component-offload"],
            "component-offload",
        ),
        ("vae", ["--vae-cpu-offload", "true"], "component-offload"),
    ],
)
def test_warmup_hints_respect_explicit_residency(
    monkeypatch, component_name, cli_args, explicit_mode, hint
):
    monkeypatch.setattr(
        PipelineConfig, "from_kwargs", lambda _: QwenImagePipelineConfig()
    )
    parser = FlexibleArgumentParser()
    ServerArgs.add_cli_args(parser)
    argv = ["--model-path", "/unused/model", "--performance-mode", "manual", *cli_args]
    monkeypatch.setattr(sys, "argv", ["sglang", *argv])
    parsed, unknown = parser.parse_known_args(argv)
    args = ServerArgs.from_cli_args(
        parsed,
        unknown,
        default_args={"text_encoder_cpu_offload": True, "vae_cpu_offload": True},
    )
    assert args.explicit_residency_mode(component_name) == explicit_mode
    mode = explicit_mode or "component-offload"
    assert args.residency_mode(component_name) == mode

    module = torch.nn.Linear(4, 4)
    expected_weights = {
        name: tensor.clone() for name, tensor in module.state_dict().items()
    }
    inputs = torch.randn(2, 4)
    expected_output = module(inputs)
    use = ComponentUse(
        "encode",
        component_name,
        preferred_ready_after_request=hint == "preferred",
        keep_ready_after_warmup=hint == "keep",
    )
    stage = _Stage(use)
    pipeline = _residency_pipeline({component_name: module}, {"encode": stage})
    manager = ComponentResidencyManager(pipeline, args)
    manager.refresh_pipeline(pipeline)
    strategy = manager.strategy_for(component_name, module)
    prepare = Mock(wraps=strategy.prepare_for_use)
    monkeypatch.setattr(strategy, "prepare_for_use", prepare)

    for is_warmup in (True, False, False):
        batch = SimpleNamespace(is_warmup=is_warmup)
        manager.begin_request([stage], batch, args)
        manager.before_stage(stage, 0, batch, args)
        manager.begin_stage()
        torch.testing.assert_close(module(inputs.cuda()).cpu(), expected_output)
        manager.end_stage()
        keep_on_warmup = is_warmup and explicit_mode is None
        expected_stage_device = (
            "cuda"
            if mode == "resident" or (keep_on_warmup and hint == "keep")
            else "cpu"
        )
        assert module.weight.device.type == expected_stage_device
        prepare.reset_mock()
        manager.finish_request()
        if explicit_mode is not None:
            prepare.assert_not_called()
        expected_device = "cuda" if mode == "resident" or keep_on_warmup else "cpu"
        assert module.weight.device.type == expected_device
        torch.cuda.synchronize()
        for name, tensor in module.state_dict().items():
            torch.testing.assert_close(
                tensor.cpu(), expected_weights[name], rtol=0, atol=0
            )


def _patch_cuda_warmup_platform(
    monkeypatch,
    *,
    max_memory_allocated=lambda: 7,
    max_memory_reserved=lambda: 9,
    memory_allocated=lambda: 2,
    memory_reserved=lambda: 3,
    reset_peak_memory_stats=None,
    empty_cache=None,
    mem_get_info=None,
):
    device_module = SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=(
            reset_peak_memory_stats if reset_peak_memory_stats is not None else Mock()
        ),
        max_memory_allocated=max_memory_allocated,
        max_memory_reserved=max_memory_reserved,
        memory_allocated=memory_allocated,
        memory_reserved=memory_reserved,
        empty_cache=empty_cache if empty_cache is not None else Mock(),
        mem_get_info=(
            mem_get_info
            if mem_get_info is not None
            else (lambda: (16 * 1024**3, 16 * 1024**3))
        ),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: False)
    monkeypatch.setattr(
        current_platform,
        "is_device_type",
        lambda device_type: device_type == "cuda",
    )
    return device_module


def test_warmup_records_use_and_transition_peaks(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)

    use = ComponentUse("denoise", "transformer")
    stage = _Stage(use)
    module = torch.nn.Linear(2, 2)
    pipeline = _residency_pipeline({"transformer": module}, {"denoise": stage})
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=Mock())
    manager.refresh_pipeline(pipeline)
    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=True), server_args)
    manager.begin_stage()
    manager.end_stage()
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    inactive_peak = WarmupPhasePeak((), 7, reserved_bytes=9)
    transformer_peak = WarmupPhasePeak(
        ("transformer",), 7, used_components=("transformer",), reserved_bytes=9
    )
    assert peaks["request:before-stage"] == inactive_peak
    assert peaks["0:denoise:setup"] == inactive_peak
    assert peaks["0:denoise:transition:idle->transformer"] == transformer_peak
    assert peaks["0:denoise:use:transformer"] == transformer_peak
    assert peaks["0:denoise:transition:transformer->idle"] == transformer_peak
    assert peaks["0:denoise:between"] == inactive_peak
    # a non-preferred component is released, so it is not held after cleanup
    assert peaks["request:cleanup:transformer"] == inactive_peak
    assert peaks["idle"] == WarmupPhasePeak((), 2, reserved_bytes=3)


def test_warmup_skips_memory_tracking_for_unsupported_pipeline(monkeypatch):
    device_module = _patch_cuda_warmup_platform(monkeypatch)

    stage = _Stage()
    pipeline = _residency_pipeline({}, {"stage": stage})
    server_args = _server_args(supports_auto_residency=False)
    manager = ComponentResidencyManager(pipeline, server_args)

    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)
    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=True), server_args)
    manager.finish_request()

    assert manager._track_warmup_memory is False
    assert manager.take_warmup_phase_peaks() == {}
    device_module.reset_peak_memory_stats.assert_not_called()


def test_warmup_records_same_component_dtype_prepare_as_transition(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)

    first = ComponentUse("stage", "transformer", target_dtype=torch.float16)
    second = ComponentUse("stage", "transformer", target_dtype=torch.bfloat16)
    stage = _Stage(first, second)
    module = torch.nn.Linear(2, 2)
    pipeline = _residency_pipeline({"transformer": module}, {"stage": stage})
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)
    manager.refresh_pipeline(pipeline)
    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)
    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=True), server_args)

    manager.begin_use(first, module=module)
    manager.begin_use(second, module=module)

    manager._record_warmup_phase_peak()
    assert manager._warmup_phase_peaks[
        "0:stage:transition:transformer->transformer"
    ] == WarmupPhasePeak(
        ("transformer",), 7, used_components=("transformer",), reserved_bytes=9
    )
    assert strategy.prepare_for_use.call_count == 2


def test_warmup_attributes_prefetch_peak_to_prefetched_component(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)

    encoder_use = ComponentUse("encode", "text_encoder")
    transformer_use = ComponentUse("denoise", "transformer", memory_intensive=True)
    encode_stage = _Stage(encoder_use)
    denoise_stage = _Stage(transformer_use)
    modules = {
        "text_encoder": torch.nn.Linear(2, 2),
        "transformer": torch.nn.Linear(2, 2),
    }
    pipeline = _residency_pipeline(
        modules, {"encode": encode_stage, "denoise": denoise_stage}
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    strategy = Mock()
    strategy.prefetch_for_use.return_value = True
    manager.strategy_for = Mock(return_value=strategy)
    manager.refresh_pipeline(pipeline)
    manager.begin_request(
        [encode_stage, denoise_stage],
        SimpleNamespace(is_warmup=True),
        server_args,
    )

    manager.before_stage(encode_stage, 0, SimpleNamespace(is_warmup=True), server_args)
    manager.begin_stage()
    manager.end_stage()
    manager.before_stage(denoise_stage, 1, SimpleNamespace(is_warmup=True), server_args)

    assert manager._warmup_phase_peaks[
        "0:encode:prefetch:transformer"
    ] == WarmupPhasePeak(
        ("text_encoder", "transformer"),
        7,
        used_components=("text_encoder",),
        prefetched_components=("transformer",),
        reserved_bytes=9,
    )
    assert manager._warmup_phase_peaks["0:encode:between"] == WarmupPhasePeak(
        (), 7, reserved_bytes=9
    )


def test_warmup_splits_sequential_component_transition(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)

    first = ComponentUse("stage", "text_encoder")
    second = ComponentUse("stage", "transformer")
    stage = _Stage(first, second)
    modules = {
        "text_encoder": torch.nn.Linear(2, 2),
        "transformer": torch.nn.Linear(2, 2),
    }
    pipeline = _residency_pipeline(modules, {"stage": stage})
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=Mock())
    manager.refresh_pipeline(pipeline)
    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)
    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=True), server_args)

    manager.begin_use(first)
    manager.begin_use(second)
    manager._record_warmup_phase_peak()

    assert manager._warmup_phase_peaks[
        "0:stage:transition:text_encoder->idle"
    ] == WarmupPhasePeak(
        ("text_encoder",), 7, used_components=("text_encoder",), reserved_bytes=9
    )
    assert manager._warmup_phase_peaks[
        "0:stage:transition:idle->transformer"
    ] == WarmupPhasePeak(
        ("transformer",), 7, used_components=("transformer",), reserved_bytes=9
    )


def _warmup_manager(monkeypatch, *uses):
    _patch_cuda_warmup_platform(monkeypatch)
    stage = _Stage(*uses)
    pipeline = SimpleNamespace(
        modules={},
        _stage_name_mapping={"stage": stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)
    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=True), server_args)
    return manager


def test_warmup_keeps_each_repeated_phase_layout(monkeypatch):
    text_use = ComponentUse("stage", "text_encoder")
    transformer_use = ComponentUse("stage", "transformer")
    manager = _warmup_manager(monkeypatch, text_use, transformer_use)

    manager._begin_warmup_phase("0:stage:between", used_uses=(text_use,))
    manager._begin_warmup_phase("0:stage:between", used_uses=(transformer_use,))
    manager._record_warmup_phase_peak()

    assert manager._warmup_phase_peaks["0:stage:between"] == WarmupPhasePeak(
        ("text_encoder",), 7, used_components=("text_encoder",), reserved_bytes=9
    )
    assert manager._warmup_phase_peaks[
        "0:stage:between:occurrence:1"
    ] == WarmupPhasePeak(
        ("transformer",), 7, used_components=("transformer",), reserved_bytes=9
    )


def test_full_weight_transition_is_its_own_phase(monkeypatch):
    use = ComponentUse("stage", "transformer")
    manager = _warmup_manager(monkeypatch, use)
    manager._begin_warmup_phase("0:stage:use:transformer", used_uses=(use,))

    with manager.full_weight_transition(["transformer", "transformer"]):
        pass
    manager._record_warmup_phase_peak()

    assert manager._warmup_phase_peaks[
        "0:stage:full-weight-transition:transformer"
    ] == WarmupPhasePeak(
        (), 7, full_weight_transition_components=("transformer",), reserved_bytes=9
    )
    # the interrupted phase resumes under its own key
    assert manager._warmup_phase_peaks["0:stage:use:transformer"] == WarmupPhasePeak(
        ("transformer",), 7, used_components=("transformer",), reserved_bytes=9
    )
    assert "0:stage:use:transformer:occurrence:1" not in manager._warmup_phase_peaks


def test_warmup_phase_layout_includes_resident_device_component(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)
    use = ComponentUse("denoise", "transformer")
    stage = _Stage(use)
    vae = torch.nn.Linear(2, 2)
    transformer = torch.nn.Linear(2, 2)
    dormant_layerwise = torch.nn.Linear(2, 2)
    pipeline = SimpleNamespace(
        modules={
            "vae": vae,
            "transformer": transformer,
            "audio_dit": dormant_layerwise,
        },
        _stage_name_mapping={"denoise": stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=Mock())
    monkeypatch.setattr(
        manager,
        "_module_device",
        lambda module: "cuda" if module in (vae, dormant_layerwise) else "cpu",
    )
    monkeypatch.setattr(
        component_manager_module,
        "is_layerwise_offloaded_module",
        lambda module: module is dormant_layerwise,
    )
    manager.refresh_pipeline(pipeline)
    manager.begin_request([stage], SimpleNamespace(is_warmup=True), server_args)
    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=True), server_args)
    manager.begin_stage()
    manager.end_stage()
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    assert peaks["request:before-stage"] == WarmupPhasePeak(
        ("vae",), 7, reserved_bytes=9
    )
    assert peaks["0:denoise:use:transformer"] == WarmupPhasePeak(
        ("transformer", "vae"), 7, used_components=("transformer",), reserved_bytes=9
    )
    assert peaks["idle"] == WarmupPhasePeak(("vae",), 2, reserved_bytes=3)
    assert manager.current_device_components() == ("vae",)


def test_warmup_preserves_reserved_peak_across_phase_resets(monkeypatch):
    stats = {"alloc": 4, "res": 5, "live_alloc": 2, "live_res": 4}

    def reset_peak_memory_stats():
        stats["alloc"] = stats["live_alloc"]
        stats["res"] = stats["live_res"]

    _patch_cuda_warmup_platform(
        monkeypatch,
        max_memory_allocated=lambda: stats["alloc"],
        max_memory_reserved=lambda: stats["res"],
        memory_allocated=lambda: stats["live_alloc"],
        memory_reserved=lambda: stats["live_res"],
        reset_peak_memory_stats=reset_peak_memory_stats,
    )
    denoise_use = ComponentUse("denoise", "transformer", memory_intensive=True)
    decode_use = ComponentUse("decode", "vae")
    denoise_stage = _Stage(denoise_use)
    decode_stage = _Stage(decode_use)
    pipeline = SimpleNamespace(
        modules={
            "transformer": torch.nn.Linear(2, 2),
            "vae": torch.nn.Linear(2, 2),
        },
        _stage_name_mapping={"denoise": denoise_stage, "decode": decode_stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=Mock())
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([denoise_stage, decode_stage], batch, server_args)

    manager.before_stage(denoise_stage, 0, batch, server_args)
    manager.begin_stage()
    stats["alloc"] = 20
    stats["res"] = 24
    stats["live_alloc"] = 8
    stats["live_res"] = 12
    manager.end_stage()

    manager.before_stage(decode_stage, 1, batch, server_args)
    manager.begin_stage()
    stats["alloc"] = 10
    stats["res"] = 12
    stats["live_alloc"] = 2
    stats["live_res"] = 4
    manager.end_stage()
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    assert peaks["0:denoise:use:transformer"].allocated_bytes == 20
    assert peaks["0:denoise:use:transformer"].reserved_bytes == 24
    assert peaks["1:decode:use:vae"].allocated_bytes == 10
    assert peaks["1:decode:use:vae"].reserved_bytes == 12
    assert peaks["idle"] == WarmupPhasePeak((), 2, reserved_bytes=4)


@pytest.mark.parametrize("outcome", ["skipped", "oom", "loaded"])
def test_warmup_cleanup_layout_reflects_actual_preload_outcome(monkeypatch, outcome):
    stats = {"alloc": 2, "res": 3, "live_alloc": 2, "live_res": 3}

    def reset_peak_memory_stats():
        stats["alloc"] = stats["live_alloc"]
        stats["res"] = stats["live_res"]

    free_bytes = 64 if outcome == "skipped" else 8 * 1024**3
    _patch_cuda_warmup_platform(
        monkeypatch,
        max_memory_allocated=lambda: stats["alloc"],
        max_memory_reserved=lambda: stats["res"],
        memory_allocated=lambda: stats["live_alloc"],
        memory_reserved=lambda: stats["live_res"],
        reset_peak_memory_stats=reset_peak_memory_stats,
        mem_get_info=lambda: (free_bytes, 16 * 1024**3),
    )
    text_encoder = torch.nn.Linear(64, 64)
    vae = torch.nn.Linear(2, 2)
    devices = {"text_encoder": "cpu", "vae": "cuda"}
    monkeypatch.setattr(
        residency_strategies,
        "_module_ready_on_local_device",
        lambda module, **kwargs: (
            devices["text_encoder"] == "cuda"
            if module is text_encoder
            else devices["vae"] == "cuda"
        ),
    )

    strategy = ComponentOffloadStrategy()

    def prepare_for_use(module, use, state):
        if outcome == "oom":
            stats["alloc"] = 18
            stats["res"] = 22
            raise torch.OutOfMemoryError("CUDA out of memory")
        devices["text_encoder"] = "cuda"
        stats["alloc"] = 12
        stats["res"] = 14
        stats["live_alloc"] = 12
        stats["live_res"] = 14

    def finish_use(module, use, state):
        devices["text_encoder"] = "cpu"
        stats["live_alloc"] = 2
        stats["live_res"] = 3

    strategy.prepare_for_use = Mock(side_effect=prepare_for_use)
    strategy.wait_for_use = Mock()
    strategy.finish_use = Mock(side_effect=finish_use)

    use = ComponentUse("encode", "text_encoder", preferred_ready_after_request=True)
    stage = _Stage(use)
    pipeline = SimpleNamespace(
        modules={"text_encoder": text_encoder, "vae": vae},
        _stage_name_mapping={"encode": stage},
        component_residency_strategies={"text_encoder": strategy},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    monkeypatch.setattr(
        manager,
        "_module_device",
        lambda module: (
            devices["text_encoder"] if module is text_encoder else devices["vae"]
        ),
    )
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    # Mark text_encoder as seen and offloaded before cleanup runs.
    manager._uses_seen["text_encoder"] = use
    manager._modules_seen["text_encoder"] = text_encoder
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    cleanup = peaks["request:cleanup:text_encoder"]
    if outcome == "loaded":
        assert cleanup == WarmupPhasePeak(
            ("text_encoder", "vae"),
            12,
            used_components=("text_encoder",),
            reserved_bytes=14,
        )
        assert peaks["idle"] == WarmupPhasePeak(
            ("text_encoder", "vae"), 12, reserved_bytes=14
        )
    elif outcome == "skipped":
        assert cleanup == WarmupPhasePeak(("vae",), 2, reserved_bytes=3)
        assert peaks["idle"] == WarmupPhasePeak(("vae",), 2, reserved_bytes=3)
    else:
        assert cleanup == WarmupPhasePeak(("vae",), 18, reserved_bytes=22)
        assert peaks["idle"] == WarmupPhasePeak(("vae",), 2, reserved_bytes=3)


def test_every_residency_strategy_reports_its_cleanup_outcome():
    from sglang.multimodal_gen.runtime.pipelines.ltx_2_pipeline import (
        LTX2TwoStageResidencyStrategy,
    )

    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    # the manager reads the returned bool; a subclass that returns None would
    # silently record a skipped preload as materialized
    assert LTX2TwoStageResidencyStrategy in set(subclasses(ComponentResidencyStrategy))
    for strategy_class in (
        ComponentResidencyStrategy,
        *subclasses(ComponentResidencyStrategy),
    ):
        if not strategy_class.__module__.startswith("sglang.multimodal_gen.runtime"):
            continue
        finish_request = strategy_class.__dict__.get("finish_request")
        if finish_request is None:
            continue
        annotation = inspect.signature(finish_request).return_annotation
        where = f"{strategy_class.__name__}.finish_request"
        assert annotation is bool or annotation == "bool", (
            f"{where} must report whether the component stayed on the device, "
            f"got {annotation!r}"
        )
        body = ast.parse(textwrap.dedent(inspect.getsource(finish_request))).body[0]
        for node in _own_returns(body):
            assert node.value is not None, (
                f"{where} returns no value at line {node.lineno} of its source, "
                "which the manager reads as a preload that did not happen"
            )
        assert _always_returns(body.body), (
            f"{where} can reach its end without returning, which Python turns into None"
        )


def _own_returns(node):
    """The function's own return statements, not a nested function's."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(child, ast.Return):
            yield child
        yield from _own_returns(child)


def _always_returns(statements) -> bool:
    if not statements:
        return False
    last = statements[-1]
    if isinstance(last, (ast.Return, ast.Raise)):
        return True
    if isinstance(last, ast.If):
        return _always_returns(last.body) and _always_returns(last.orelse)
    if isinstance(last, ast.With):
        return _always_returns(last.body)
    if isinstance(last, ast.Try):
        handled = all(_always_returns(h.body) for h in last.handlers)
        body = _always_returns(last.body) or _always_returns(last.orelse)
        return _always_returns(last.finalbody) or (handled and body)
    return False


@pytest.mark.parametrize("entered_phase", [True, False])
def test_ltx2_two_stage_cleanup_outcome_reaches_the_warmup_record(
    entered_phase, monkeypatch
):
    from sglang.multimodal_gen.runtime.pipelines.ltx_2_pipeline import (
        LTX2TwoStageResidencyStrategy,
    )

    _patch_cuda_warmup_platform(monkeypatch)
    transformer_2 = torch.nn.Linear(2, 2)
    use = ComponentUse("denoise", "transformer_2", preferred_ready_after_request=True)
    stage = _Stage(use)
    pipeline = SimpleNamespace(
        modules={"transformer_2": transformer_2},
        _stage_name_mapping={"denoise": stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    # stage2 is the phase of transformer_2; enter_phase only switches to it
    # when the controller can, and leaves the active phase alone when it cannot
    controller = SimpleNamespace(_active_phase="stage1")
    strategy = LTX2TwoStageResidencyStrategy(controller)
    strategy.enter_phase = Mock(
        side_effect=lambda phase: (
            setattr(controller, "_active_phase", phase) if entered_phase else None
        )
    )
    strategy.finish_use = Mock()
    manager.strategy_for = Mock(return_value=strategy)
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    manager._uses_seen["transformer_2"] = use
    manager._modules_seen["transformer_2"] = transformer_2
    manager.finish_request()

    cleanup = manager.take_warmup_phase_peaks()["request:cleanup:transformer_2"]
    assert cleanup.used_components == (("transformer_2",) if entered_phase else ())


def test_warmup_includes_shared_components_in_stage_use_timeline(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)
    audio_use = ComponentUse("denoise", "audio_dit")
    video_use = ComponentUse("denoise", "video_dit", phase="video_dit")
    vae_use = ComponentUse("decode", "vae")
    denoise_stage = _Stage(audio_use, video_use)
    decode_stage = _Stage(vae_use)
    audio_dit = torch.nn.Linear(2, 2)
    video_dit = torch.nn.Linear(2, 2)
    vae = torch.nn.Linear(2, 2)
    pipeline = SimpleNamespace(
        modules={"audio_dit": audio_dit, "video_dit": video_dit, "vae": vae},
        _stage_name_mapping={"denoise": denoise_stage, "decode": decode_stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=Mock())
    # Even a layerwise shared module skipped by the device scan stays attributed.
    monkeypatch.setattr(
        component_manager_module,
        "is_layerwise_offloaded_module",
        lambda module: module is audio_dit,
    )
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([denoise_stage, decode_stage], batch, server_args)

    manager.before_stage(denoise_stage, 0, batch, server_args)
    manager.ensure_ready(audio_use, module=audio_dit)
    manager.begin_use(video_use, module=video_dit)
    manager.end_stage()

    manager.before_stage(decode_stage, 1, batch, server_args)
    manager.begin_stage()
    manager.end_stage()
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    assert peaks["0:denoise:transition:idle->audio_dit"] == WarmupPhasePeak(
        ("audio_dit",), 7, used_components=("audio_dit",), reserved_bytes=9
    )
    assert peaks["0:denoise:transition:idle->video_dit"] == WarmupPhasePeak(
        ("audio_dit", "video_dit"),
        7,
        used_components=("audio_dit", "video_dit"),
        reserved_bytes=9,
    )
    assert peaks["0:denoise:use:video_dit"] == WarmupPhasePeak(
        ("audio_dit", "video_dit"),
        7,
        used_components=("audio_dit", "video_dit"),
        reserved_bytes=9,
    )
    assert peaks["0:denoise:transition:video_dit->idle"] == WarmupPhasePeak(
        ("audio_dit", "video_dit"),
        7,
        used_components=("audio_dit", "video_dit"),
        reserved_bytes=9,
    )
    assert peaks["1:decode:use:vae"] == WarmupPhasePeak(
        ("vae",), 7, used_components=("vae",), reserved_bytes=9
    )


def test_warmup_includes_shared_component_prepared_during_active_use(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)
    refiner_use = ComponentUse("refine", "transformer_2")
    vae_use = ComponentUse("refine", "vae")
    refine_stage = _Stage(refiner_use, vae_use)
    refiner = torch.nn.Linear(2, 2)
    vae = torch.nn.Linear(2, 2)
    pipeline = SimpleNamespace(
        modules={"transformer_2": refiner, "vae": vae},
        _stage_name_mapping={"refine": refine_stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=Mock())
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([refine_stage], batch, server_args)
    manager.before_stage(refine_stage, 0, batch, server_args)

    manager.begin_use(refiner_use, module=refiner)
    manager.ensure_ready(vae_use, module=vae)
    manager.end_use(refiner_use, module=refiner)
    manager.end_stage()
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    assert peaks["0:refine:transition:transformer_2->vae"] == WarmupPhasePeak(
        ("transformer_2", "vae"),
        7,
        used_components=("transformer_2", "vae"),
        reserved_bytes=9,
    )
    assert peaks["0:refine:use:transformer_2:occurrence:1"] == WarmupPhasePeak(
        ("transformer_2", "vae"),
        7,
        used_components=("transformer_2", "vae"),
        reserved_bytes=9,
    )


@pytest.mark.parametrize("prefetch_succeeds", [True, False])
def test_warmup_tracks_next_request_prefetch_before_idle_snapshot(
    monkeypatch, prefetch_succeeds
):
    stats = {"alloc": 7, "res": 9, "live_alloc": 2, "live_res": 3}

    def reset_peak_memory_stats():
        stats["alloc"] = stats["live_alloc"]
        stats["res"] = stats["live_res"]

    _patch_cuda_warmup_platform(
        monkeypatch,
        max_memory_allocated=lambda: stats["alloc"],
        max_memory_reserved=lambda: stats["res"],
        memory_allocated=lambda: stats["live_alloc"],
        memory_reserved=lambda: stats["live_res"],
        reset_peak_memory_stats=reset_peak_memory_stats,
    )
    use = ComponentUse(
        "denoise",
        "transformer",
        phase="denoise",
        memory_intensive=True,
        prefetch_after_request=True,
    )
    stage = _Stage(use)
    transformer = torch.nn.Linear(2, 2)
    devices = {"transformer": "cpu"}

    def prefetch_for_use(module, component_use, state):
        if not prefetch_succeeds:
            return False
        devices["transformer"] = "cuda"
        stats["alloc"] = 15
        stats["res"] = 19
        stats["live_alloc"] = 14
        stats["live_res"] = 18
        return True

    strategy = Mock()
    strategy.prefetch_for_use.side_effect = prefetch_for_use
    strategy.finish_request.return_value = False
    pipeline = SimpleNamespace(
        modules={"transformer": transformer},
        _stage_name_mapping={"denoise": stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=strategy)
    monkeypatch.setattr(
        manager, "_module_device", lambda module: devices["transformer"]
    )
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    manager.begin_stage()
    manager.end_stage()
    manager.finish_request()

    peaks = manager.take_warmup_phase_peaks()
    if prefetch_succeeds:
        assert peaks["request:prefetch:denoise"] == WarmupPhasePeak(
            ("transformer",),
            15,
            prefetched_components=("transformer",),
            reserved_bytes=19,
        )
        assert peaks["idle"] == WarmupPhasePeak(("transformer",), 14, reserved_bytes=18)
    else:
        assert peaks["request:prefetch:denoise"] == WarmupPhasePeak(
            (), 2, reserved_bytes=3
        )
        assert peaks["idle"] == WarmupPhasePeak((), 2, reserved_bytes=3)


def test_ordinary_request_skips_warmup_layout_construction(monkeypatch):
    _patch_cuda_warmup_platform(monkeypatch)
    first = ComponentUse("denoise", "transformer", phase="cond")
    second = ComponentUse("denoise", "transformer_2", phase="uncond")
    upcoming = ComponentUse("decode", "vae", memory_intensive=True)
    denoise_stage = _Stage(first, second)
    decode_stage = _Stage(upcoming)
    pipeline = SimpleNamespace(
        modules={
            "transformer": torch.nn.Linear(2, 2),
            "transformer_2": torch.nn.Linear(2, 2),
            "vae": torch.nn.Linear(2, 2),
        },
        _stage_name_mapping={"denoise": denoise_stage, "decode": decode_stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    strategy = Mock()
    strategy.prefetch_for_use.return_value = True
    strategy.finish_request.return_value = False
    manager.strategy_for = Mock(return_value=strategy)
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=False)
    manager.begin_request([denoise_stage, decode_stage], batch, server_args)
    assert manager._track_warmup_memory is False

    stage_used_uses = Mock(
        side_effect=AssertionError("ordinary requests must not build warmup layouts")
    )
    begin_warmup_phase = Mock(
        side_effect=AssertionError("ordinary requests must not enter warmup phases")
    )
    monkeypatch.setattr(manager, "_stage_used_uses", stage_used_uses)
    monkeypatch.setattr(manager, "_begin_warmup_phase", begin_warmup_phase)

    manager.before_stage(denoise_stage, 0, batch, server_args)
    manager.begin_use(first)
    manager.begin_use(second)
    manager.end_use(second)
    manager.end_stage()
    manager.finish_request()

    stage_used_uses.assert_not_called()
    begin_warmup_phase.assert_not_called()


def test_warmup_tail_prefetch_oom_preserves_completed_phases(monkeypatch):
    stats = {"alloc": 4, "res": 5, "live_alloc": 2, "live_res": 3}

    def reset_peak_memory_stats():
        stats["alloc"] = stats["live_alloc"]
        stats["res"] = stats["live_res"]

    _patch_cuda_warmup_platform(
        monkeypatch,
        max_memory_allocated=lambda: stats["alloc"],
        max_memory_reserved=lambda: stats["res"],
        memory_allocated=lambda: stats["live_alloc"],
        memory_reserved=lambda: stats["live_res"],
        reset_peak_memory_stats=reset_peak_memory_stats,
    )
    use = ComponentUse(
        "denoise",
        "transformer",
        phase="denoise",
        memory_intensive=True,
        prefetch_after_request=True,
    )
    stage = _Stage(use)
    transformer = torch.nn.Linear(2, 2)
    strategy = Mock()
    strategy.finish_request.return_value = False
    strategy.prefetch_for_use.side_effect = torch.OutOfMemoryError("CUDA out of memory")
    pipeline = SimpleNamespace(
        modules={"transformer": transformer},
        _stage_name_mapping={"denoise": stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=strategy)
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    manager.begin_stage()
    stats["alloc"] = 20
    stats["res"] = 24
    manager.end_stage()

    with pytest.raises(torch.OutOfMemoryError, match="CUDA out of memory"):
        manager.finish_request()

    assert manager._track_warmup_memory is False
    peaks = manager.take_warmup_phase_peaks()
    assert peaks["0:denoise:use:denoise"] == WarmupPhasePeak(
        ("transformer",), 20, used_components=("transformer",), reserved_bytes=24
    )
    assert "request:cleanup:transformer" in peaks
    assert "idle" not in peaks


def test_warmup_tail_prefetch_oom_still_reports_its_peaks_to_the_record(monkeypatch):
    from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_module
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker

    stats = {"alloc": 4, "res": 5, "live_alloc": 2, "live_res": 3}

    def reset_peak_memory_stats():
        stats["alloc"] = stats["live_alloc"]
        stats["res"] = stats["live_res"]

    _patch_cuda_warmup_platform(
        monkeypatch,
        max_memory_allocated=lambda: stats["alloc"],
        max_memory_reserved=lambda: stats["res"],
        memory_allocated=lambda: stats["live_alloc"],
        memory_reserved=lambda: stats["live_res"],
        reset_peak_memory_stats=reset_peak_memory_stats,
    )
    use = ComponentUse(
        "denoise",
        "transformer",
        phase="denoise",
        memory_intensive=True,
        prefetch_after_request=True,
    )
    stage = _Stage(use)

    def prefetch_for_use(*args, **kwargs):
        # the restore that runs out of memory is the largest moment of all
        stats["alloc"] = 30
        stats["res"] = 36
        raise torch.OutOfMemoryError("CUDA out of memory")

    strategy = Mock()
    strategy.finish_request.return_value = False
    strategy.prefetch_for_use.side_effect = prefetch_for_use
    pipeline = SimpleNamespace(
        modules={"transformer": torch.nn.Linear(2, 2)},
        _stage_name_mapping={"denoise": stage},
        component_residency_strategies={},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.strategy_for = Mock(return_value=strategy)
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=True)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    manager.begin_stage()
    stats["alloc"] = 20
    stats["res"] = 24
    manager.end_stage()
    with pytest.raises(torch.OutOfMemoryError):
        manager.finish_request()

    worker = GPUWorker.__new__(GPUWorker)
    worker._auto_residency_warmup_records = []
    worker.pipeline = None
    with patch.object(
        gpu_worker_module,
        "peek_global_component_residency_manager",
        return_value=manager,
    ):
        worker._record_server_warmup_memory(
            req=SimpleNamespace(metrics=None),
            workload=(64, 64, 1, 1),
            baseline_allocated_bytes=2,
            baseline_reserved_bytes=3,
            succeeded=False,
        )

    (record,) = worker._auto_residency_warmup_records
    assert record.phase_peak_allocated_bytes["0:denoise:use:denoise"] == 20
    assert record.peak_allocated_bytes == 30
    assert record.peak_reserved_bytes == 36
    # the planner reads a failed record phase by phase, so the moment that ran
    # out of memory has to name the components it was holding: left to the
    # request-level reading it arrives as request:untracked, whose layout is
    # scanned after the rollback and is empty
    assert record.phase_peak_allocated_bytes["request:prefetch:denoise"] == 30
    assert record.phase_active_components["request:prefetch:denoise"] == (
        "transformer",
    )
    assert record.phase_prefetched_components["request:prefetch:denoise"] == (
        "transformer",
    )
    assert "request:untracked" not in record.phase_peak_allocated_bytes


def _manager_for_stage(stage, modules):
    pipeline = _residency_pipeline(modules, {"stage": stage})
    server_args = SimpleNamespace(enable_layerwise_nvtx_marker=False)
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    manager.begin_request([stage], SimpleNamespace(is_warmup=False), server_args)
    return manager, server_args


def test_declared_use_dtypes_skips_components_whose_uses_disagree():
    """Only a dtype every use agrees on may be baked into a layerwise host store;
    an I2V VAE encodes in fp32 and decodes in bf16, so it keeps its load dtype."""
    stage = _Stage(
        ComponentUse("decode", "vae", target_dtype=torch.bfloat16),
        ComponentUse("encode", "i2v_vae", target_dtype=torch.float32),
        ComponentUse("decode", "i2v_vae", target_dtype=torch.bfloat16),
        ComponentUse("encode", "text_encoder"),
    )
    modules = {
        name: torch.nn.Linear(2, 2) for name in ("vae", "i2v_vae", "text_encoder")
    }
    manager, _ = _manager_for_stage(stage, modules)

    assert manager.declared_use_dtypes() == {"vae": torch.bfloat16}


def _dtype_manager(stage, modules, residency="resident"):
    pipeline = _residency_pipeline(modules, {"stage": stage})
    server_args = SimpleNamespace(
        enable_layerwise_nvtx_marker=False,
        residency_mode=lambda _: residency,
        pin_cpu_memory=False,
    )
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    return manager


_ENCODE_FP32 = ComponentUse("encode", "vae", target_dtype=torch.float32)
_DECODE_BF16 = ComponentUse("decode", "vae", target_dtype=torch.bfloat16)


def test_only_components_whose_uses_disagree_keep_load_dtype():
    stage = _Stage(
        ComponentUse("decode", "t2v_vae", target_dtype=torch.bfloat16),
        _ENCODE_FP32,
        _DECODE_BF16,
        ComponentUse("encode", "text_encoder"),
        ComponentUse("denoise", "text_encoder", target_dtype=torch.bfloat16),
    )
    modules = {
        name: torch.nn.Linear(2, 2) for name in ("t2v_vae", "vae", "text_encoder")
    }
    manager = _dtype_manager(stage, modules)

    assert {
        name: manager.strategy_for(name, module).keep_load_dtype
        for name, module in modules.items()
    } == {"t2v_vae": False, "vae": True, "text_encoder": False}
    t2v_vae = modules["t2v_vae"]
    manager.strategy_for("t2v_vae", t2v_vae).prepare_for_use(
        t2v_vae, stage.uses[0], ResidencyState()
    )
    assert t2v_vae.weight.dtype == torch.bfloat16
    assert use_dtype_copies_dtype(t2v_vae) is None


@pytest.mark.parametrize("before_first_request", [False, True])
def test_reports_components_with_mixed_use_dtypes(before_first_request):
    stages = [
        _Stage(_ENCODE_FP32),
        _Stage(ComponentUse("denoise", "transformer", target_dtype=torch.bfloat16)),
        _Stage(_DECODE_BF16),
    ]
    manager = _dtype_manager(stages[0], {})

    if before_first_request:
        assert manager.components_with_mixed_use_dtypes(stages) == {"vae"}
        assert manager._ordered_uses == ()
    else:
        manager.begin_request(
            stages, SimpleNamespace(is_warmup=False), manager.server_args
        )
        assert manager.components_with_mixed_use_dtypes() == {"vae"}


def test_placement_modules_include_lazy_request_components():
    pipeline_module, stale_module, lazy_module = (
        torch.nn.Linear(2, 2) for _ in range(3)
    )
    manager = _dtype_manager(_Stage(), {"transformer": pipeline_module})
    manager._modules_seen = {
        "transformer": stale_module,
        "condition_image_encoder": lazy_module,
    }

    assert manager.placement_modules() == {
        "transformer": pipeline_module,
        "condition_image_encoder": lazy_module,
    }


def test_invalidate_component_strategies_rebuilds_only_named_components():
    modules = {name: torch.nn.Linear(2, 2) for name in ("vae", "text_encoder")}
    manager = _dtype_manager(_Stage(), modules)
    cached = {name: manager.strategy_for(name, m) for name, m in modules.items()}

    manager.invalidate_component_strategies(["vae"])

    assert manager.strategy_for("vae", modules["vae"]) is not cached["vae"]
    assert (
        manager.strategy_for("text_encoder", modules["text_encoder"])
        is (cached["text_encoder"])
    )


@pytest.mark.parametrize(
    "originals_device",
    [
        None,
        pytest.param("cpu", marks=_requires_accelerator),
    ],
)
def test_failed_enter_use_dtype_points_every_tensor_back_at_its_original(
    monkeypatch, originals_device
):
    """A cast that fails partway must not leave tensors on copies leave_use_dtype cannot
    find, which would silently run every later use in the copy dtype."""
    module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    module[0].register_buffer("scale", torch.ones(4))
    if originals_device is not None:
        # originals a previous use left on the device move to the host with the copies
        module.to(_test_device("cuda" if torch.cuda.is_available() else "mps"))
        originals_device = torch.device(originals_device)
    refs = _tensor_refs(module)
    original_to = torch.Tensor.to
    casts = []

    def fail_third_cast(tensor, *args, **kwargs):
        if kwargs.get("dtype") == torch.float16:
            casts.append(tensor)
            if len(casts) == 3:
                raise torch.OutOfMemoryError("CUDA out of memory")
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fail_third_cast)
    with pytest.raises(torch.OutOfMemoryError):
        enter_use_dtype(module, torch.float16, originals_device=originals_device)
    monkeypatch.setattr(torch.Tensor, "to", original_to)

    # the two tensors cast before the failure had their originals moved, if asked to
    moved = 0 if originals_device is None else 2
    for index, (owner, tensors, name, tensor, data_ptr) in enumerate(refs):
        assert tensors[name].dtype == torch.float32, name
        if index < moved:
            assert tensors[name].device == originals_device, name
        else:
            assert tensors[name] is tensor and tensor.data_ptr() == data_ptr, name
    assert use_dtype_copies_dtype(module) is None


@pytest.mark.parametrize(
    "residency",
    [
        "resident",
        pytest.param(
            "component-offload",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
        pytest.param(
            "snapshot-offload",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_mixed_dtype_uses_never_round_the_load_dtype_weights(residency):
    """An I2V VAE encodes in fp32 and decodes in bf16: no decode may round the
    fp32 weights a later encode reads, or request 1 differs from request 2."""
    module = torch.nn.Linear(8, 8)
    original = {k: v.detach().clone() for k, v in module.state_dict().items()}
    manager = _dtype_manager(
        _Stage(_ENCODE_FP32, _DECODE_BF16), {"vae": module}, residency
    )
    strategy = manager.strategy_for("vae", module)
    state = ResidencyState()

    for _ in range(2):
        for use in (_ENCODE_FP32, _DECODE_BF16):
            strategy.prepare_for_use(module, use, state)
            strategy.wait_for_use(module, use, state)
            for name, tensor in module.state_dict().items():
                expected = original[name].to(use.target_dtype)
                assert tensor.dtype == use.target_dtype
                torch.testing.assert_close(tensor.cpu(), expected, rtol=0, atol=0)
            strategy.finish_use(module, use, state)
    if residency != "resident":
        assert module.weight.device.type == "cpu"
        assert module.weight.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_component_offload_decode_holds_only_the_dtype_copies():
    """A decode that starts while the fp32 VAE is still on the device holds only
    its bf16 copies there, as the in-place cast did."""
    module = torch.nn.Linear(256, 256, bias=False)
    original = module.weight.detach().clone()
    manager = _dtype_manager(
        _Stage(_ENCODE_FP32, _DECODE_BF16), {"vae": module}, "component-offload"
    )
    strategy = manager.strategy_for("vae", module)
    state = ResidencyState()
    strategy.prepare_for_use(module, _ENCODE_FP32, state)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated() - original.numel() * 4

    strategy.prepare_for_use(module, _DECODE_BF16, state)
    torch.cuda.synchronize()

    assert torch.cuda.memory_allocated() - baseline == original.numel() * 2
    assert module.weight.dtype == torch.bfloat16
    torch.testing.assert_close(
        module.weight.cpu(), original.to(torch.bfloat16), rtol=0, atol=0
    )
    strategy.finish_use(module, _DECODE_BF16, state)
    assert module.weight.device.type == "cpu"
    assert module.weight.dtype == torch.float32
    torch.testing.assert_close(module.weight, original, rtol=0, atol=0)


def test_weight_update_and_sleep_reach_the_load_dtype_weights():
    module = torch.nn.Linear(4, 4, bias=False)
    manager = _dtype_manager(_Stage(_ENCODE_FP32, _DECODE_BF16), {"vae": module})
    strategy = manager.strategy_for("vae", module)
    state = ResidencyState()
    strategy.prepare_for_use(module, _DECODE_BF16, state)

    _release_device_state(module)
    assert use_dtype_copies_dtype(module) is None
    assert module.weight.dtype == torch.float32
    strategy.prepare_for_use(module, _DECODE_BF16, state)
    # not representable in bf16, so an update written into the copy would round
    value = 1.0 + 2**-12
    _load_weights_into_module(module, [("weight", torch.full((4, 4), value))])
    strategy.prepare_for_use(module, _ENCODE_FP32, state)

    assert module.weight.dtype == torch.float32
    assert torch.all(module.weight.cpu() == value)


def _server_args_with_component_offload(component_name):
    server_args = ServerArgs.__new__(ServerArgs)
    server_args.component_residency = {component_name: "component-offload"}
    return server_args


def test_explicit_component_offload_requires_a_declared_request_use():
    stage = _Stage()
    pipeline = _residency_pipeline(
        {"auxiliary": torch.nn.Linear(2, 2)}, {"stage": stage}
    )
    server_args = _server_args_with_component_offload("auxiliary")
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)

    with pytest.raises(
        ComponentResidencyError,
        match="'auxiliary'.*ComponentUse declaration",
    ):
        manager.begin_request([stage], SimpleNamespace(is_warmup=False), server_args)


def test_declared_component_use_admits_explicit_component_offload():
    stage = _Stage(ComponentUse("stage", "auxiliary"))
    pipeline = _residency_pipeline(
        {"auxiliary": torch.nn.Linear(2, 2)}, {"stage": stage}
    )
    server_args = _server_args_with_component_offload("auxiliary")
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)

    manager.begin_request([stage], SimpleNamespace(is_warmup=False), server_args)


@pytest.mark.parametrize(
    "mode", ["component-offload", "snapshot-offload", "layerwise-offload"]
)
def test_partial_execution_validates_the_full_pipeline(mode):
    validation = _Stage()
    encoding = _Stage(ComponentUse("encode", "text_encoder"))
    denoising = _Stage(ComponentUse("denoise", "transformer"))
    pipeline = _residency_pipeline(
        {name: torch.nn.Linear(2, 2) for name in ("text_encoder", "transformer")},
        {"validate": validation, "encode": encoding, "denoise": denoising},
    )
    server_args = _server_args_with_component_offload("transformer")
    server_args.component_residency = dict.fromkeys(pipeline.modules, mode)
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)

    for stages in ([validation], [encoding, denoising]):
        manager.begin_request(stages, SimpleNamespace(is_warmup=False), server_args)
        assert manager.state.stages == stages
        assert manager._ordered_uses == tuple(
            use for stage in stages for use in stage.component_uses(server_args)
        )
        manager.finish_request()


def test_single_component_stage_is_prepared_at_stage_entry():
    module = torch.nn.Linear(2, 2)
    use = ComponentUse("stage", "text_encoder")
    stage = _Stage(use)
    manager, server_args = _manager_for_stage(stage, {"text_encoder": module})
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()

    strategy.prepare_for_use.assert_called_once_with(module, use, manager.state)
    strategy.wait_for_use.assert_called_once_with(module, use, manager.state)


def test_explicit_component_use_is_prepared_only_at_call_site():
    module = torch.nn.Linear(2, 2)
    use = ComponentUse("stage", "text_encoder", start_at_stage_entry=False)
    stage = _Stage(use)
    manager, server_args = _manager_for_stage(stage, {"text_encoder": module})
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()

    strategy.prepare_for_use.assert_not_called()

    manager.begin_use(use)

    strategy.prepare_for_use.assert_called_once_with(module, use, manager.state)
    strategy.wait_for_use.assert_called_once_with(module, use, manager.state)


def test_realtime_text_encoder_use_starts_at_call_site():
    stage = RealtimeTextEncodingStage.__new__(RealtimeTextEncodingStage)
    stage.text_encoders = [None]
    stage._registered_stage_name = None

    uses = stage.component_uses(
        SimpleNamespace(component_precisions={}, pipeline_config=None),
        "RealtimeTextEncodingStage",
    )

    assert len(uses) == 1
    assert uses[0].component_name == "text_encoder"
    assert uses[0].start_at_stage_entry is False


def test_image_encoder_use_has_exact_precision():
    stage = ImageEncodingStage.__new__(ImageEncodingStage)
    stage.image_encoder = object()
    stage.text_encoder = None
    stage._registered_stage_name = None

    uses = stage.component_uses(
        SimpleNamespace(component_precisions={"image_encoder": "fp16"}),
        "ImageEncodingStage",
    )

    assert [(use.component_name, use.target_dtype) for use in uses] == [
        ("image_encoder", torch.float16)
    ]


def test_image_encoder_use_preserves_loaded_dtype_without_override():
    stage = ImageEncodingStage.__new__(ImageEncodingStage)
    stage.image_encoder = object()
    stage.text_encoder = None
    stage._registered_stage_name = None

    uses = stage.component_uses(
        SimpleNamespace(component_precisions={}),
        "ImageEncodingStage",
    )

    assert [(use.component_name, use.target_dtype) for use in uses] == [
        ("image_encoder", None)
    ]


def test_qwen_layered_uses_loaded_text_encoder(monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines import qwen_image

    text_encoder = object()
    stage = SimpleNamespace()
    stage_kwargs = {}
    pipeline = qwen_image.QwenImageLayeredPipeline.__new__(
        qwen_image.QwenImageLayeredPipeline
    )
    pipeline.model_path = "model"
    pipeline.modules = {
        name: object()
        for name in (
            "text_encoder",
            "vae",
            "tokenizer",
            "processor",
            "transformer",
            "scheduler",
        )
    }
    pipeline.modules["text_encoder"] = text_encoder
    pipeline.add_stage_factory = lambda _role, factory, _name: factory()
    pipeline.add_standard_timestep_preparation_stage = lambda **_kwargs: None
    pipeline.add_standard_denoising_stage = lambda: None
    pipeline.add_standard_decoding_stage = lambda: None

    def create_stage(**kwargs):
        stage_kwargs.update(kwargs)
        return stage

    monkeypatch.setattr(
        qwen_image, "QwenImageLayeredBeforeDenoisingStage", create_stage
    )
    server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            vae_precision="bf16",
            text_encoder_precisions=("bf16",),
        )
    )

    pipeline.create_pipeline_stages(server_args)

    assert stage_kwargs["text_encoder"] is text_encoder


def test_single_component_stage_is_finished_at_stage_exit():
    module = torch.nn.Linear(2, 2)
    use = ComponentUse("stage", "text_encoder")
    stage = _Stage(use)
    manager, server_args = _manager_for_stage(stage, {"text_encoder": module})
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()
    manager.end_stage()

    strategy.finish_use.assert_called_once_with(module, use, manager.state)


def test_adjacent_stages_reuse_the_same_component_interval():
    module = torch.nn.Linear(2, 2)
    first_use = ComponentUse("first", "text_encoder")
    second_use = ComponentUse("second", "text_encoder")
    first_stage = _Stage(first_use)
    second_stage = _Stage(second_use)
    pipeline = _residency_pipeline(
        {"text_encoder": module}, {"first": first_stage, "second": second_stage}
    )
    server_args = SimpleNamespace(enable_layerwise_nvtx_marker=False)
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    manager.begin_request(
        [first_stage, second_stage], SimpleNamespace(is_warmup=False), server_args
    )
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)

    manager.before_stage(first_stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()
    manager.end_stage()
    manager.before_stage(second_stage, 1, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()
    manager.end_stage()

    strategy.prepare_for_use.assert_called_once_with(module, first_use, manager.state)
    strategy.finish_use.assert_called_once_with(module, second_use, manager.state)


def test_adjacent_same_component_replacement_finishes_old_instance():
    first_module = torch.nn.Linear(2, 2)
    second_module = torch.nn.Linear(2, 2)
    first_use = ComponentUse("first", "text_encoder")
    second_use = ComponentUse("second", "text_encoder")
    first_stage = _Stage(first_use)
    second_stage = _Stage(second_use)
    pipeline = _residency_pipeline(
        {"text_encoder": first_module}, {"first": first_stage, "second": second_stage}
    )
    server_args = SimpleNamespace(enable_layerwise_nvtx_marker=False)
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    manager.begin_request(
        [first_stage, second_stage],
        SimpleNamespace(is_warmup=False),
        server_args,
    )
    first_strategy = Mock()
    second_strategy = Mock()
    manager.strategy_for = Mock(
        side_effect=lambda _component_name, module: (
            first_strategy if module is first_module else second_strategy
        )
    )

    manager.begin_use(first_use, module=first_module)
    manager.begin_use(second_use, module=second_module)

    first_strategy.finish_use.assert_called_once_with(
        first_module, first_use, manager.state
    )
    second_strategy.prepare_for_use.assert_called_once_with(
        second_module, second_use, manager.state
    )


def test_multi_component_stage_controls_its_use_intervals():
    uses = (
        ComponentUse("stage", "text_encoder"),
        ComponentUse("stage", "vae"),
    )
    stage = _Stage(*uses)
    manager, server_args = _manager_for_stage(stage, {})
    manager.begin_use = Mock()

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()

    manager.begin_use.assert_not_called()


def test_dynamic_component_is_prepared_when_stage_supplies_its_module():
    use = ComponentUse("stage", "dynamic_encoder")
    stage = _Stage(use)
    manager, server_args = _manager_for_stage(stage, {})
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_stage()
    module = torch.nn.Linear(2, 2)
    manager.begin_use(use, module=module)

    strategy.prepare_for_use.assert_called_once_with(module, use, manager.state)
    strategy.wait_for_use.assert_called_once_with(module, use, manager.state)


def test_component_is_not_kept_across_another_component_use():
    text_use = ComponentUse("stage", "text_encoder")
    stage = _Stage(
        text_use,
        ComponentUse("stage", "transformer"),
        ComponentUse("stage", "text_encoder", phase="second"),
    )
    module = torch.nn.Linear(2, 2)
    manager, server_args = _manager_for_stage(stage, {"text_encoder": module})
    strategy = Mock()
    manager.strategy_for = Mock(return_value=strategy)

    manager.before_stage(stage, 0, SimpleNamespace(is_warmup=False), server_args)
    manager.begin_use(text_use)
    manager.end_use(text_use)

    strategy.finish_use.assert_called_once_with(module, text_use, manager.state)


def _dual_expert_manager():
    names = ("transformer", "transformer_2")
    uses = {
        name: ComponentUse("denoise", name, phase=name, memory_intensive=True)
        for name in names
    }
    denoise = _Stage(*uses.values())
    decode = _Stage(ComponentUse("decode", "vae", memory_intensive=True))
    pipeline = _residency_pipeline(
        {name: torch.nn.Linear(2, 2) for name in (*names, "vae")},
        {"denoise": denoise, "decode": decode},
    )
    server_args = SimpleNamespace(enable_layerwise_nvtx_marker=False)
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)
    batch = SimpleNamespace(is_warmup=False)
    manager.begin_request([denoise, decode], batch, server_args)
    manager.before_stage(denoise, 0, batch, server_args)
    return manager, uses


@pytest.mark.parametrize(
    "offload, experts_run, expected_finished",
    [
        (True, ("transformer",), ["transformer"]),
        # Non-offload strategies prefetch transformer_2 while transformer runs.
        (False, ("transformer",), ["transformer", "transformer_2"]),
        (True, ("transformer", "transformer_2"), ["transformer", "transformer_2"]),
    ],
    ids=["one-expert-offload", "one-expert-prefetch-while-busy", "both-experts"],
)
def test_stage_exit_does_not_keep_unused_same_stage_expert(
    offload, experts_run, expected_finished
):
    manager, uses = _dual_expert_manager()
    strategy = Mock(spec=ComponentOffloadStrategy) if offload else Mock()
    strategy.prefetch_for_use.return_value = True
    manager.strategy_for = Mock(return_value=strategy)

    for name in experts_run:
        manager.begin_use(uses[name])
    # DenoisingStage finishes its DiT inside the stage; the executor then
    # calls end_stage.
    manager.finish_active_use()
    manager.end_stage()

    finished = [
        call.args[1].component_name for call in strategy.finish_use.call_args_list
    ]
    assert finished == expected_finished
    assert strategy.prefetch_for_use.call_args.args[1].component_name == "vae"
    assert manager._use_key(uses["transformer_2"]) not in manager._prefetched_use_keys


class _SimulatedDeviceModule(torch.nn.Module):
    def __init__(self, device_type: str = "cpu") -> None:
        super().__init__()
        self.device_type = device_type

    def parameters(self, recurse: bool = True):
        yield SimpleNamespace(device=torch.device(self.device_type))


class _SimulatedMpsOffloadStrategy:
    def prepare_for_use(self, module, use, state) -> None:
        module.device_type = "mps"

    def wait_for_use(self, module, use, state) -> None:
        pass

    def prefetch_for_use(self, module, use, state) -> bool:
        return False

    def finish_use(self, module, use, state) -> None:
        module.device_type = "cpu"

    def finish_request(self, module, use, state, *, preferred: bool) -> bool:
        module.device_type = "cpu"
        return False


def test_mps_request_tail_and_large_release_empty_cache_safely(monkeypatch):
    from sglang.multimodal_gen.runtime.managers.memory_managers import (
        component_manager as component_manager_mod,
    )
    from sglang.multimodal_gen.runtime.platforms.mps import MpsPlatform

    mps_platform = MpsPlatform()
    monkeypatch.setattr(mps_platform, "is_npu", lambda: False)
    monkeypatch.setattr(mps_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(component_manager_mod, "current_platform", mps_platform)

    module = _SimulatedDeviceModule("cpu")
    use = ComponentUse("decode", "vae", memory_intensive=True)
    stage = _Stage(use)
    strategy = _SimulatedMpsOffloadStrategy()
    pipeline = SimpleNamespace(
        modules={"vae": module},
        _stage_name_mapping={"decode": stage},
        component_residency_strategies={"vae": strategy},
    )
    server_args = _server_args()
    manager = ComponentResidencyManager(pipeline, server_args)
    manager.refresh_pipeline(pipeline)

    empty_calls = []
    mps_like_module = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: empty_calls.append("mps"),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda: mps_like_module)

    batch = SimpleNamespace(is_warmup=False)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    manager.begin_use(use)
    assert manager._module_on_supported_device(module)
    assert empty_calls == []

    manager.end_use(use)
    assert not manager._module_on_supported_device(module)
    assert empty_calls == ["mps"]

    manager.finish_request()
    assert empty_calls == ["mps", "mps"]

    # CPU-only hosts return torch.cpu (is_available() is True, no empty_cache).
    monkeypatch.setattr(torch, "get_device_module", lambda: torch.cpu)
    manager.begin_request([stage], batch, server_args)
    manager.before_stage(stage, 0, batch, server_args)
    manager.begin_use(use)
    assert manager._module_on_supported_device(module)
    manager.end_use(use)
    assert not manager._module_on_supported_device(module)
    manager.finish_request()
    assert empty_calls == ["mps", "mps"]
