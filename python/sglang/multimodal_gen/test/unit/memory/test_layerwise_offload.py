import copy
import gc
import os
import pathlib
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp8Config,
)
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    _ModelOptFp8OffloadAdapter,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    host as host_memory_budget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentResidencyManager,
    ComponentUse,
    ResidencyState,
    build_component_residency_strategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    manager as layerwise_offload_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    mapped as mapped_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    mixin,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    staged as staged_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    RESIDENCY_LIFETIME_PERMANENT,
    RESIDENCY_LIFETIME_STAGE,
    RESIDENCY_POLICY_LEADING,
    RESIDENCY_POLICY_STRIDED,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    LayerwiseOffloadManager,
    compute_streamed_layers,
    is_offload_placeholder,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    LayerwiseUsageTracker,
    is_layerwise_offloaded_module,
    is_resident_layerwise_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.setup import (
    configure_layerwise_offload_modules,
    get_layerwise_offload_component_names_for_pipeline,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
    iter_materialized_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    strategies as component_residency_strategies_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    ComponentResidencyError,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    ComponentOffloadStrategy,
    LayerwiseOffloadStrategy,
    ResidentStrategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.targets import (
    component_runtime_weight_bytes,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.test.unit.memory._helpers import (
    _FakeDeviceModule,
    _FakeEvent,
    _FakeStream,
    _patch_fake_device,
)


class _DummyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self.weight = torch.nn.Parameter(base.t())
        self.bias = torch.nn.Parameter(torch.arange(3, dtype=torch.float32))


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_DummyBlock()])


class _NestedDummyModel(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["encoder.blocks"]

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _DummyModel()


class _NestedSameNamedBlocksModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_refiner = _DummyModel()
        self.blocks = torch.nn.ModuleList([_DummyBlock()])


class _SharedBuffer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "cache", torch.arange(12, dtype=torch.float32).reshape(6, 2)
        )


class _SharedBufferLayer(torch.nn.Module):
    def __init__(self, shared: _SharedBuffer) -> None:
        super().__init__()
        self.shared = shared
        self.weight = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float32))


class _SharedBufferModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        shared = _SharedBuffer()
        self.blocks = torch.nn.ModuleList(
            [_SharedBufferLayer(shared), _SharedBufferLayer(shared)]
        )


class _OrderedLinearLayer(torch.nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(2, dtype=torch.float32) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight


class _ReverseLayerwiseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [
                _OrderedLinearLayer(2.0),
                _OrderedLinearLayer(3.0),
                _OrderedLinearLayer(5.0),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in reversed(self.blocks):
            x = block(x)
        return x


class _NestedEncoderDummyModel(_NestedDummyModel):
    layerwise_offload_dit_group_enabled = False


class _LayerwiseComponent(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self, enabled: bool) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_DummyBlock()])
        self.layerwise_offload_managers = [SimpleNamespace(enabled=enabled)]


class _TestServerArgs(SimpleNamespace):
    layerwise_background_copy = ServerArgs.layerwise_background_copy
    canonical_residency_mode = ServerArgs.canonical_residency_mode
    configured_residency_mode = ServerArgs.configured_residency_mode
    explicit_residency_mode = ServerArgs.explicit_residency_mode
    _legacy_component_offload_flag = staticmethod(
        ServerArgs._legacy_component_offload_flag
    )
    residency_mode = ServerArgs.residency_mode
    auto_residency_mode = ServerArgs.auto_residency_mode
    host_pin_budget = ServerArgs.host_pin_budget
    is_arg_explicitly_set = ServerArgs.is_arg_explicitly_set
    is_explicit_layerwise_offload_component = (
        ServerArgs.is_explicit_layerwise_offload_component
    )
    should_cpu_offload_component = ServerArgs.should_cpu_offload_component
    record_component_layerwise_capability = (
        ServerArgs.record_component_layerwise_capability
    )
    _parse_component_value_map = staticmethod(ServerArgs._parse_component_value_map)
    layerwise_tuning_for = ServerArgs.layerwise_tuning_for
    is_layerwise_residency_policy_explicit = (
        ServerArgs.is_layerwise_residency_policy_explicit
    )
    node_local_gpu_worker_count = ServerArgs.node_local_gpu_worker_count


def _server_args(**kwargs):
    defaults = dict(
        component_residency=None,
        disagg_role=RoleType.MONOLITHIC,
        performance_mode="auto",
        _required_resident_components=set(),
        _component_layerwise_capabilities={},
        _explicit_arg_names=set(),
        cpu_offload_components=None,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        layerwise_offload_components=None,
        text_encoder_cpu_offload=False,
        image_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        dit_offload_prefetch_size=1,
        dit_layerwise_resident_layers=0.0,
        dit_layerwise_residency_policy=RESIDENCY_POLICY_LEADING,
        dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_STAGE,
        layerwise_prefetch_size={},
        layerwise_resident_layers={},
        layerwise_residency_policy={},
        layerwise_residency_lifetime={},
        pin_cpu_memory=False,
        num_gpus=1,
        nnodes=1,
        # the pin budget ranks candidates by bytes x steps, and reads the step
        # count off the pipeline's sampling defaults
        pipeline_class_name=None,
    )
    defaults.update(kwargs)
    return _TestServerArgs(**defaults)


def test_layerwise_offload_preserves_non_contiguous_stride(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    model = _DummyModel()
    original_weight = model.blocks[0].weight.detach().clone()
    original_stride = model.blocks[0].weight.stride()
    assert not model.blocks[0].weight.is_contiguous()

    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )

    meta = manager._weight_metadata[0]["blocks.0.weight"]
    assert meta["preserve_strides"] is True

    restored_weight = model.blocks[0].weight.data
    assert restored_weight.shape == original_weight.shape
    assert restored_weight.stride() == original_stride
    assert not restored_weight.is_contiguous()
    assert torch.equal(restored_weight, original_weight)

    manager.release_layer(0)
    manager.prefetch_layer(0, non_blocking=False)

    reloaded_weight = model.blocks[0].weight.data
    assert reloaded_weight.stride() == original_stride
    assert not reloaded_weight.is_contiguous()
    assert torch.equal(reloaded_weight, original_weight)


def test_layerwise_reload_keeps_size_one_dim_strides(monkeypatch):
    """A contiguous weight's size-one-dim strides survive a reload; they decide
    the memory format convolutions run in (a 1x1x1 conv in channels_last_3d)."""
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    model = _DummyModel()
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3, 1, 1, 1)
    model.blocks[0].weight = torch.nn.Parameter(
        weight.to(memory_format=torch.channels_last_3d)
    )
    original_stride = model.blocks[0].weight.stride()
    assert model.blocks[0].weight.is_contiguous()
    assert original_stride != weight.stride()

    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )
    manager.release_layer(0)
    manager.prefetch_layer(0, non_blocking=False)

    reloaded_weight = model.blocks[0].weight.data
    assert reloaded_weight.stride() == original_stride
    assert torch.equal(reloaded_weight, weight)


def test_layerwise_offload_uses_normal_tensors_under_inference_mode(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    model = _DummyModel()
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )

    with torch.inference_mode():
        manager.release_layer(0)
        manager.prefetch_layer(0, non_blocking=False)

    assert model.blocks[0].weight._version >= 0
    assert model.blocks[0].bias._version >= 0


def test_layerwise_offload_does_not_capture_nested_same_named_layers(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    model = _NestedSameNamedBlocksModel()
    refiner_weight = model.token_refiner.blocks[0].weight.detach().clone()
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )

    managed_names = {
        name for metadata in manager._weight_metadata.values() for name in metadata
    }
    assert managed_names
    assert all(name.startswith("blocks.") for name in managed_names)
    assert torch.equal(model.token_refiner.blocks[0].weight, refiner_weight)


def test_layerwise_offload_keeps_shared_buffers_resident(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    model = _SharedBufferModel()
    original_cache = model.blocks[0].shared.cache.detach().clone()

    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=2,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )

    assert not any(
        "cache" in name
        for metadata in manager._weight_metadata.values()
        for name in metadata
    )
    manager.release_layer(0)

    cache = model.blocks[1].shared.cache
    assert torch.equal(cache, original_cache)
    assert torch.equal(cache.index_select(0, torch.tensor([2])), original_cache[2:3])


def test_layerwise_offload_loads_current_layer_for_reverse_execution(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    model = _ReverseLayerwiseModel()
    x = torch.ones(1, 2, dtype=torch.float32)
    expected = model(x)

    LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=3,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )

    assert torch.equal(model(x), expected)


def test_modelopt_fp8_adapter_keeps_layerwise_offload_enabled():
    server_args = SimpleNamespace(
        dit_cpu_offload=True,
        dit_layerwise_offload=True,
    )
    quant_config = ModelOptFp8Config(is_checkpoint_fp8_serialized=True)

    _ModelOptFp8OffloadAdapter._maybe_disable_incompatible_dit_offload_modes(
        server_args=server_args,
        quant_config=quant_config,
    )

    assert server_args.dit_cpu_offload is False
    assert server_args.dit_layerwise_offload is True


def test_modelopt_fp8_adapter_does_not_change_online_fp8_offload():
    server_args = SimpleNamespace(
        dit_cpu_offload=True,
        dit_layerwise_offload=False,
        quantization="fp8",
    )

    _ModelOptFp8OffloadAdapter._maybe_disable_incompatible_dit_offload_modes(
        server_args=server_args,
        quant_config=Fp8Config(),
    )

    assert server_args.dit_cpu_offload is True


def test_layerwise_capability_selects_layerwise_strategy_for_any_component():
    module = _LayerwiseComponent(enabled=True)

    assert is_layerwise_offloaded_module(module)
    strategy = build_component_residency_strategy(
        "text_encoder", module, _server_args(text_encoder_cpu_offload=True)
    )

    assert isinstance(strategy, LayerwiseOffloadStrategy)


def test_layerwise_pipeline_selection_uses_dit_group(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    layerwise_module = _NestedDummyModel()
    modules = {
        "text_encoder": layerwise_module,
        "text_encoder_alias": layerwise_module,
        "scheduler": object(),
    }

    selected = get_layerwise_offload_component_names_for_pipeline(modules)
    configured = configure_layerwise_offload_modules(modules, _server_args())

    assert selected == ["text_encoder", "text_encoder_alias"]
    assert configured == ["text_encoder"]
    assert is_layerwise_offloaded_module(layerwise_module)


def test_configure_layerwise_offload_skips_required_resident_components(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    text_encoder = _NestedEncoderDummyModel()
    transformer = _NestedDummyModel()
    modules = {"text_encoder": text_encoder, "transformer": transformer}
    args = _server_args(_required_resident_components={"text_encoder"})

    configured = configure_layerwise_offload_modules(
        modules,
        args,
        component_names=["text_encoder", "transformer"],
    )

    assert configured == ["transformer"]
    assert not is_layerwise_offloaded_module(text_encoder)
    assert is_layerwise_offloaded_module(transformer)


def test_pin_budget_ranks_by_steps_resolved_from_model_index(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    import sglang.multimodal_gen.registry as registry_mod

    class _Sampling:
        num_inference_steps = 50

    monkeypatch.setattr(
        registry_mod,
        "get_model_info",
        lambda *args, **kwargs: SimpleNamespace(sampling_param_cls=_Sampling),
    )

    # Same byte size on purpose: with the steps resolved, the stepped DiT
    # outranks the encoder; with the silent steps=1 fallback the ranking
    # ties and stable sort keeps the encoder first.
    text_encoder = _NestedEncoderDummyModel()
    transformer = _NestedDummyModel()
    modules = {"text_encoder": text_encoder, "transformer": transformer}

    configured = configure_layerwise_offload_modules(
        modules,
        _server_args(model_path="/models/minimax-h3"),
        component_names=["text_encoder", "transformer"],
    )

    assert configured == ["transformer", "text_encoder"], (
        "the pipeline is resolved from model_index when no override is set, "
        "so the stepped DiT must claim the pin budget before the "
        "once-per-request encoder"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_snapshot_and_layerwise_share_the_residency_managers_pin_budget(monkeypatch):
    transformer = _NestedDummyModel()
    vae = torch.nn.Linear(4, 4, bias=False)
    encoder = torch.nn.Linear(32, 32, bias=False)
    modules = {"transformer": transformer, "vae": vae, "text_encoder": encoder}
    pipeline = SimpleNamespace(
        modules=modules, _stage_name_mapping={}, component_residency_strategies={}
    )
    args = _server_args(
        component_residency={
            "transformer": "layerwise-offload",
            "vae": "snapshot-offload",
            "text_encoder": "snapshot-offload",
        },
        pin_cpu_memory=True,
        num_gpus=8,
        nnodes=2,
    )
    monkeypatch.setattr(
        host_memory_budget, "host_memory_available_bytes", lambda: 32 * 1024**3
    )
    manager = ComponentResidencyManager(pipeline, args)
    budget = manager.host_pin_budget
    assert args.node_local_gpu_worker_count == 4
    assert budget.available_bytes == 8 * 1024**3
    budget.available_bytes = host_memory_budget.MIN_HOST_RESERVE_BYTES + 1024
    budget.reserve_bytes = host_memory_budget.MIN_HOST_RESERVE_BYTES
    configured = configure_layerwise_offload_modules(modules, args, pin_budget=budget)
    assert configured == ["transformer"]
    layerwise = transformer.layerwise_offload_managers[0]
    assert layerwise._pin_budget is budget
    booked = budget.committed_bytes
    assert 0 < booked < 1024 - 64
    for name in ("vae", "text_encoder"):
        module = modules[name]
        strategy = manager.strategy_for(name, module)
        use = ComponentUse("encode", name)
        strategy.prepare_for_use(module, use, ResidencyState())
        strategy.finish_use(module, use, ResidencyState())
        assert budget.committed_bytes == booked + 64
        assert module.weight.is_pinned() == (name == "vae")
    transformer.disable_offload()
    layerwise.release_host_stores()
    assert budget.committed_bytes == 64


class TestAutoResidencyLayerwiseHooks:
    @pytest.fixture(autouse=True)
    def _cpu_device(self, monkeypatch):
        monkeypatch.setattr(
            layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
        )
        monkeypatch.setattr(
            layerwise_offload_mod.current_platform, "device_type", "cpu"
        )
        # allocate on the CPU, but resolve placement as on an accelerator host
        monkeypatch.setattr(
            layerwise_offload_mod.current_platform, "is_cpu", lambda: False
        )

    def test_lazy_layerwise_setup_spends_from_the_managers_ledger(self, monkeypatch):
        monkeypatch.setattr(
            host_memory_budget, "host_copies_are_redundant", lambda: False
        )
        monkeypatch.setattr(
            host_memory_budget, "host_memory_available_bytes", lambda: 40 * 1024**3
        )
        transformer = _NestedDummyModel()
        modules = {"transformer": transformer}
        args = _server_args(
            component_residency={"transformer": LAYERWISE_OFFLOAD}, num_gpus=8, nnodes=2
        )
        pipeline = SimpleNamespace(
            modules=modules, _stage_name_mapping={}, component_residency_strategies={}
        )
        budget = ComponentResidencyManager(pipeline, args).host_pin_budget

        assert args.host_pin_budget() is budget
        assert budget.available_bytes == 10 * 1024**3
        assert configure_layerwise_offload_modules(modules, args) == ["transformer"]
        assert transformer.layerwise_offload_managers[0]._pin_budget is budget

    @pytest.mark.parametrize(
        "auto_mode, layerwise",
        [
            (None, True),
            (RESIDENT, False),
            (COMPONENT_OFFLOAD, False),
            (LAYERWISE_OFFLOAD, True),
        ],
    )
    def test_auto_residency_mode_gates_default_layerwise_setup(
        self, auto_mode, layerwise
    ):
        module = _NestedEncoderDummyModel()
        args = _server_args(
            layerwise_offload_components=["text_encoder"],
            _auto_residency_modes={}
            if auto_mode is None
            else {"text_encoder": auto_mode},
        )

        configured = configure_layerwise_offload_modules(
            {"text_encoder": module}, args, component_names=["text_encoder"]
        )

        assert configured == (["text_encoder"] if layerwise else [])
        assert is_layerwise_offloaded_module(module) == layerwise

    def test_explicit_residency_policy_is_scoped_to_the_selected_component(self):
        assert not _server_args().is_layerwise_residency_policy_explicit(
            "transformer", dit_group=True
        )
        args = _server_args(
            _explicit_arg_names={"dit_layerwise_residency_policy"},
            dit_layerwise_residency_policy=RESIDENCY_POLICY_STRIDED,
            layerwise_residency_policy={"text_encoder": RESIDENCY_POLICY_STRIDED},
        )

        assert args.is_layerwise_residency_policy_explicit(
            "transformer", dit_group=True
        )
        assert args.is_layerwise_residency_policy_explicit(
            "text_encoder", dit_group=False
        )
        assert not args.is_layerwise_residency_policy_explicit("vae", dit_group=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("explicit", [None, "canonical", "legacy"])
@pytest.mark.parametrize("keep_after_warmup", [False, True])
def test_explicit_layerwise_offload_disables_request_end_preload(
    monkeypatch, explicit, keep_after_warmup
):
    args = _server_args(
        component_residency=(
            {"text_encoder": "layerwise-offload"} if explicit == "canonical" else None
        ),
        layerwise_offload_components=["text_encoder"],
        _explicit_arg_names=(
            {"layerwise_offload_components"} if explicit == "legacy" else set()
        ),
        enable_layerwise_nvtx_marker=False,
        pipeline_config=SimpleNamespace(supports_auto_residency=False),
    )
    module = _NestedDummyModel()
    use = ComponentUse(
        "encode",
        "text_encoder",
        preferred_ready_after_request=True,
        keep_ready_after_warmup=keep_after_warmup,
    )
    stage = SimpleNamespace(component_uses=lambda *_: [use])
    pipeline = SimpleNamespace(
        modules={"text_encoder": module},
        _stage_name_mapping={"encode": stage},
        component_residency_strategies={},
    )
    configure_layerwise_offload_modules(pipeline.modules, args)
    manager = ComponentResidencyManager(pipeline, args)
    manager.refresh_pipeline(pipeline)
    strategy = manager.strategy_for("text_encoder", module)
    assert isinstance(strategy, LayerwiseOffloadStrategy)
    prepare = Mock(wraps=strategy.prepare_for_use)
    monkeypatch.setattr(strategy, "prepare_for_use", prepare)
    release = Mock(wraps=module.layerwise_offload_managers[0].release_after_use)
    monkeypatch.setattr(
        module.layerwise_offload_managers[0], "release_after_use", release
    )

    for is_warmup in (True, False, False):
        batch = SimpleNamespace(is_warmup=is_warmup)
        manager.begin_request([stage], batch, args)
        manager.before_stage(stage, 0, batch, args)
        manager.begin_stage()
        prepare.reset_mock()
        release.reset_mock()
        manager.end_stage()
        manager.finish_request()
        if explicit is not None:
            prepare.assert_not_called()
            release.assert_called()
        elif not (is_warmup and keep_after_warmup):
            prepare.assert_called_once()
    module.disable_offload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_layerwise_pin_lease_includes_alignment_and_survives_host_aliases():
    budget = host_memory_budget.HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + 76
    )
    for _ in range(2):
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3)])
        manager = LayerwiseOffloadManager(
            model=model,
            layers_attr_str="blocks",
            num_layers=1,
            enabled=True,
            pin_cpu_memory=True,
            pin_budget=budget,
        )
        # 36 bytes of weights, 28 bytes of alignment, then a 12-byte bias
        assert budget.committed_bytes == 76
        host_alias = manager._consolidated_cpu_weights[0][torch.float32].detach()
        manager.remove_forward_hooks()
        manager.load_all_layers()
        torch.cuda.synchronize()
        manager.enabled = False
        manager.release_host_stores()
        assert budget.committed_bytes == 76
        del host_alias, manager, model
        gc.collect()
        assert budget.committed_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stride,allocation_bytes", [(1, 16), (3, 40)])
def test_layerwise_budget_uses_view_allocation_not_the_backing_storage(
    stride, allocation_bytes
):
    model = torch.nn.Module()
    block = torch.nn.Module()
    source = torch.arange(32, dtype=torch.float32)[1 : 1 + 4 * stride : stride]
    expected = source.clone()
    block.weight = torch.nn.Parameter(source)
    model.blocks = torch.nn.ModuleList([block])
    budget = host_memory_budget.HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + allocation_bytes
    )
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    assert budget.committed_bytes == allocation_bytes
    manager.load_all_layers()
    torch.cuda.synchronize()
    torch.testing.assert_close(block.weight.cpu(), expected, rtol=0, atol=0)
    manager.remove_forward_hooks()
    manager.enabled = False
    manager.release_host_stores()
    assert budget.committed_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_layerwise_allocation_refunds_only_unallocated_allowance(monkeypatch):
    budget = host_memory_budget.HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + 1024
    )
    assert budget.request(component_name="other", weight_bytes=64)
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(2)])
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=2,
        enabled=True,
        initialize=False,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    empty = torch.empty
    allocations = 0

    def fail_second_pin(*args, **kwargs):
        nonlocal allocations
        if kwargs.get("pin_memory"):
            allocations += 1
            if allocations == 2:
                raise RuntimeError("pin allocation failed")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_second_pin)
    with pytest.raises(RuntimeError, match="pin allocation failed"):
        manager.initialize()
    assert allocations == 2
    gc.collect()
    assert budget.committed_bytes == 64 + 76
    del manager, model
    gc.collect()
    assert budget.committed_bytes == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("source_device", ["cpu", "cuda"])
@pytest.mark.parametrize("fallback", [None, "register", "shared_storage"])
def test_consolidated_host_copy_order_and_fallback(
    monkeypatch, source_device, fallback
):
    numel = mapped_weights._REGISTER_MIN_BYTES // 4
    expected = torch.arange(numel, dtype=torch.float32)
    model = torch.nn.Module()
    block = torch.nn.Module()
    block.weight = torch.nn.Parameter(expected.to(source_device).clone())
    model.blocks = torch.nn.ModuleList([block])
    budget = host_memory_budget.HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + numel * 4
    )
    register = mapped_weights._pin_in_place
    registrations = []

    def observe_registration(tensor):
        if (
            source_device == "cpu"
            and fallback != "shared_storage"
            and not registrations
        ):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        registrations.append(tensor.data_ptr())
        return False if fallback == "register" else register(tensor)

    monkeypatch.setattr(mapped_weights, "_pin_in_place", observe_registration)
    if fallback == "shared_storage":
        monkeypatch.setattr(mapped_weights, "_shared_storage", lambda _: None)
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    assert registrations
    host_alias = manager._consolidated_cpu_weights[0][torch.float32].detach()
    assert host_alias.is_pinned()
    assert host_alias.untyped_storage().nbytes() == numel * 4
    torch.testing.assert_close(host_alias, expected, rtol=0, atol=0)
    assert budget.committed_bytes == numel * 4
    manager.load_all_layers()
    torch.cuda.synchronize()
    torch.testing.assert_close(block.weight.cpu(), expected, rtol=0, atol=0)
    manager.remove_forward_hooks()
    manager.enabled = False
    manager.release_host_stores()
    assert budget.committed_bytes == numel * 4
    del host_alias, manager, model, block
    gc.collect()
    assert budget.committed_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cpu_copy_failure_returns_unregistered_pin_allowance(monkeypatch):
    numel = mapped_weights._REGISTER_MIN_BYTES // 4
    model = torch.nn.Module()
    block = torch.nn.Module()
    block.weight = torch.nn.Parameter(torch.ones(numel))
    model.blocks = torch.nn.ModuleList([block])
    budget = host_memory_budget.HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + numel * 4 + 64
    )
    assert budget.request(component_name="other", weight_bytes=64)
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        initialize=False,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    original_copy = torch.Tensor.copy_

    def fail_copy(target, source, *args, **kwargs):
        if target.device.type == "cpu" and source.numel() == numel:
            raise RuntimeError("CPU weight copy failed")
        return original_copy(target, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_copy)
    with pytest.raises(RuntimeError, match="CPU weight copy failed"):
        manager.initialize()
    gc.collect()
    assert budget.committed_bytes == 64
    assert block.weight.numel() == numel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "source_device,numel,registration_failure",
    [
        ("cpu", 4, False),
        ("cuda", mapped_weights._REGISTER_MIN_BYTES // 4, False),
        ("cpu", mapped_weights._REGISTER_MIN_BYTES // 4, True),
    ],
)
def test_pinned_copy_failure_retains_lease_for_live_alias(
    monkeypatch, source_device, numel, registration_failure
):
    model = torch.nn.Module()
    block = torch.nn.Module()
    block.weight = torch.nn.Parameter(torch.ones(numel, device=source_device))
    model.blocks = torch.nn.ModuleList([block])
    budget = host_memory_budget.HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + numel * 4 + 64
    )
    assert budget.request(component_name="other", weight_bytes=64)
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        initialize=False,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    if registration_failure:
        monkeypatch.setattr(mapped_weights, "_pin_in_place", lambda _: False)
    original_copy = torch.Tensor.copy_
    aliases = []

    def fail_pinned_copy(target, source, *args, **kwargs):
        if target.device.type == "cpu" and target.is_pinned():
            aliases.append(target.detach())
            raise RuntimeError("pinned weight copy failed")
        return original_copy(target, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_pinned_copy)
    with pytest.raises(RuntimeError, match="pinned weight copy failed"):
        manager.initialize()
    assert len(aliases) == 1
    assert aliases[0].is_pinned()
    assert budget.committed_bytes == 64 + numel * 4
    assert block.weight.numel() == numel
    aliases.clear()
    gc.collect()
    assert budget.committed_bytes == 64


def test_layerwise_configuration_filters_by_component_name(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    text_encoder = _NestedEncoderDummyModel()
    transformer = _NestedDummyModel()
    vae = _NestedDummyModel()
    modules = {
        "custom_encoder_name": text_encoder,
        "custom_transformer_name": transformer,
        "custom_vae_name": vae,
    }

    configured = configure_layerwise_offload_modules(
        modules, _server_args(), component_names=["custom_encoder_name"]
    )

    assert configured == ["custom_encoder_name"]
    assert is_layerwise_offloaded_module(text_encoder)
    assert not is_layerwise_offloaded_module(transformer)
    assert not is_layerwise_offloaded_module(vae)


def test_layerwise_configuration_casts_to_declared_use_dtype(monkeypatch):
    """A layerwise component runs in the dtype its uses declare, as a resident one
    does; a mixed-dtype component keeps its per-parameter dtypes."""
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    vae = _NestedEncoderDummyModel()
    mixed = _NestedEncoderDummyModel()
    mixed.encoder.blocks[0].bias.data = mixed.encoder.blocks[0].bias.data.bfloat16()

    configure_layerwise_offload_modules(
        {"vae": vae, "mixed": mixed},
        _server_args(),
        component_names=["vae", "mixed"],
        use_dtypes={"vae": torch.bfloat16, "mixed": torch.bfloat16},
    )

    def stored_dtypes(module):
        return {
            meta["dtype"]
            for manager in module.layerwise_offload_managers
            for metadata in manager._weight_metadata.values()
            for meta in metadata.values()
        }

    assert stored_dtypes(vae) == {torch.bfloat16}
    assert stored_dtypes(mixed) == {torch.float32, torch.bfloat16}


def test_layerwise_configuration_default_group_selects_non_dit_defaults(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    text_encoder = _NestedEncoderDummyModel()
    text_encoder_2 = _NestedEncoderDummyModel()
    transformer = _NestedDummyModel()
    image_encoder = _NestedEncoderDummyModel()
    vae = _NestedEncoderDummyModel()
    audio_vae = _NestedEncoderDummyModel()
    vocoder = _NestedEncoderDummyModel()
    spatial_upsampler = _NestedEncoderDummyModel()
    condition_image_encoder = _NestedEncoderDummyModel()
    modules = {
        "text_encoder": text_encoder,
        "text_encoder_2": text_encoder_2,
        "transformer": transformer,
        "image_encoder": image_encoder,
        "vae": vae,
        "audio_vae": audio_vae,
        "vocoder": vocoder,
        "spatial_upsampler": spatial_upsampler,
        "condition_image_encoder": condition_image_encoder,
    }

    configured = configure_layerwise_offload_modules(
        modules, _server_args(), component_names=["default"]
    )

    assert get_layerwise_offload_component_names_for_pipeline(modules, ["default"]) == [
        "text_encoder",
        "text_encoder_2",
        "image_encoder",
        "vae",
        "condition_image_encoder",
    ]
    assert configured == [
        "text_encoder",
        "text_encoder_2",
        "image_encoder",
        "vae",
        "condition_image_encoder",
    ]
    assert is_layerwise_offloaded_module(text_encoder)
    assert is_layerwise_offloaded_module(text_encoder_2)
    assert not is_layerwise_offloaded_module(transformer)
    assert is_layerwise_offloaded_module(image_encoder)
    assert is_layerwise_offloaded_module(vae)
    assert not is_layerwise_offloaded_module(audio_vae)
    assert not is_layerwise_offloaded_module(vocoder)
    assert not is_layerwise_offloaded_module(spatial_upsampler)
    assert is_layerwise_offloaded_module(condition_image_encoder)

    for component_name, module in (
        ("audio_vae", audio_vae),
        ("vocoder", vocoder),
        ("spatial_upsampler", spatial_upsampler),
    ):
        configured = configure_layerwise_offload_modules(
            modules, _server_args(), component_names=[component_name]
        )
        assert configured == [component_name]
        assert is_layerwise_offloaded_module(module)


def test_layerwise_configuration_all_selects_every_capable_component(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    text_encoder = _NestedEncoderDummyModel()
    transformer = _NestedDummyModel()
    modules = {
        "custom_encoder_name": text_encoder,
        "custom_transformer_name": transformer,
        "scheduler": object(),
    }

    configured = configure_layerwise_offload_modules(
        modules, _server_args(), component_names=["all"]
    )

    assert configured == ["custom_encoder_name", "custom_transformer_name"]
    assert is_layerwise_offloaded_module(text_encoder)
    assert is_layerwise_offloaded_module(transformer)


def test_explicit_layerwise_all_rejects_unsupported_modules():
    modules = {
        "text_encoder": _NestedEncoderDummyModel(),
        "unsupported_adapter": torch.nn.Linear(2, 2),
        "scheduler": object(),
    }

    with pytest.raises(ComponentResidencyError, match="unsupported_adapter"):
        configure_layerwise_offload_modules(
            modules, _server_args(), component_names=["all"]
        )


def test_explicit_layerwise_dit_rejects_unsupported_dit():
    modules = {"transformer": torch.nn.Linear(2, 2)}

    with pytest.raises(ComponentResidencyError, match="transformer"):
        configure_layerwise_offload_modules(
            modules, _server_args(), component_names=["dit"]
        )


def test_explicit_layerwise_exact_selector_rejects_non_module(monkeypatch):
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "is_cpu", lambda: False)
    server_args = _server_args(component_residency={"scheduler": LAYERWISE_OFFLOAD})

    with pytest.raises(ComponentResidencyError, match="scheduler"):
        configure_layerwise_offload_modules(
            {"scheduler": object()}, server_args, warn_missing=False
        )


def test_auto_layerwise_skips_unsupported_component(monkeypatch):
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "is_cpu", lambda: False)
    server_args = _server_args(
        layerwise_offload_components=["text_encoder"],
        text_encoder_cpu_offload=True,
    )

    configured = configure_layerwise_offload_modules(
        {"text_encoder": torch.nn.Linear(2, 2)},
        server_args,
        component_names=["text_encoder"],
        warn_missing=False,
    )

    assert configured == []
    assert server_args.residency_mode("text_encoder") == COMPONENT_OFFLOAD


def test_canonical_selector_does_not_make_auto_layerwise_selection_strict(
    monkeypatch,
):
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "is_cpu", lambda: False)
    server_args = _server_args(
        component_residency={"transformer": RESIDENT},
        layerwise_offload_components=["text_encoder"],
        text_encoder_cpu_offload=True,
    )

    configured = configure_layerwise_offload_modules(
        {"text_encoder": torch.nn.Linear(2, 2)},
        server_args,
        warn_missing=True,
    )

    assert configured == []
    assert server_args.residency_mode("text_encoder") == COMPONENT_OFFLOAD


def test_legacy_cpu_offload_flag_selects_component_offload_strategy():
    strategy = build_component_residency_strategy(
        "text_encoder", _DummyModel(), _server_args(text_encoder_cpu_offload=True)
    )
    assert isinstance(strategy, ComponentOffloadStrategy)

    strategy = build_component_residency_strategy(
        "unknown_component", _DummyModel(), _server_args(text_encoder_cpu_offload=True)
    )
    assert isinstance(strategy, ResidentStrategy)


def test_component_residency_strategy_selection_is_direct():
    for mode, strategy_type in (
        (RESIDENT, ResidentStrategy),
        (COMPONENT_OFFLOAD, ComponentOffloadStrategy),
    ):
        strategy = build_component_residency_strategy(
            "text_encoder",
            _DummyModel(),
            _server_args(component_residency={"text_encoder": mode}),
        )
        assert isinstance(strategy, strategy_type)


def test_explicit_layerwise_requires_component_support():
    server_args = _server_args(component_residency={"text_encoder": LAYERWISE_OFFLOAD})

    with pytest.raises(ValueError, match="did not enable layerwise offload"):
        build_component_residency_strategy("text_encoder", _DummyModel(), server_args)


def test_resident_strategy_prepares_local_device_without_dtype(monkeypatch):
    calls = []

    def fake_module_to_local_device(module, *, dtype=None):
        calls.append((module, dtype))

    monkeypatch.setattr(
        component_residency_strategies_mod,
        "_module_to_local_device",
        fake_module_to_local_device,
    )
    module = _DummyModel()

    ResidentStrategy().prepare_for_use(
        module,
        ComponentUse(stage_name="DenoisingStage", component_name="transformer"),
        SimpleNamespace(),
    )

    assert calls == [(module, None)]


def test_resident_strategy_keeps_fsdp_managed_module_owned_by_fsdp(monkeypatch):
    calls = []

    def fake_module_to_local_device(module, *, dtype=None):
        calls.append((module, dtype))

    monkeypatch.setattr(
        component_residency_strategies_mod,
        "_module_to_local_device",
        fake_module_to_local_device,
    )
    monkeypatch.setattr(
        component_residency_strategies_mod,
        "is_fsdp_managed_module",
        lambda _module: True,
    )
    module = _DummyModel()

    ResidentStrategy().prepare_for_use(
        module,
        ComponentUse(stage_name="TextEncodingStage", component_name="text_encoder"),
        SimpleNamespace(),
    )

    assert calls == []


def test_layerwise_offload_aligns_contiguous_tensor_offsets(monkeypatch):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")

    class _AlignedDummyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.arange(9, dtype=torch.float32).reshape(3, 3)
            )
            self.bias = torch.nn.Parameter(torch.arange(3, dtype=torch.float32))

    class _AlignedDummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_AlignedDummyBlock()])

    model = _AlignedDummyModel()
    original_weight = model.blocks[0].weight.detach().clone()
    original_bias = model.blocks[0].bias.detach().clone()

    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=1,
    )

    weight_meta = manager._weight_metadata[0]["blocks.0.weight"]
    bias_meta = manager._weight_metadata[0]["blocks.0.bias"]
    assert weight_meta["preserve_strides"] is False
    assert bias_meta["preserve_strides"] is False
    assert weight_meta["offset"] == 0
    assert bias_meta["offset"] % 8 == 0

    restored_weight = model.blocks[0].weight.data
    restored_bias = model.blocks[0].bias.data
    assert restored_weight.data_ptr() % 32 == 0
    assert restored_bias.data_ptr() % 32 == 0
    assert torch.equal(restored_weight, original_weight)
    assert torch.equal(restored_bias, original_bias)


# ---------------------------------------------------------------------------
# --dit-layerwise-resident-layers: keep N leading layers resident (retained
# across denoise steps), streaming only the tail with the prefetch window.
# ---------------------------------------------------------------------------
class _MultiBlockModel(torch.nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_DummyBlock() for _ in range(n)])


class _ResidentComponent(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self, n: int) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_DummyBlock() for _ in range(n)])


class _ParkableResidentComponent(_ResidentComponent):
    def __init__(self, n: int) -> None:
        super().__init__(n)
        self.non_layer = torch.nn.Parameter(torch.ones(2))


class _AuxiliaryResidentComponent(_ResidentComponent):
    layerwise_offload_dit_group_enabled = False


class _MultiGroupComponent(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["small_blocks", "large_blocks"]

    def __init__(self) -> None:
        super().__init__()
        self.small_blocks = torch.nn.ModuleList([_DummyBlock()])
        self.large_blocks = torch.nn.ModuleList(
            [_DummyBlock(), _DummyBlock(), _DummyBlock()]
        )
        self.non_layer = torch.nn.Parameter(torch.ones(2))
        self.to_parameter_shapes = []

    def to(self, *args, **kwargs):
        self.to_parameter_shapes.append(
            {name: tuple(param.shape) for name, param in self.named_parameters()}
        )
        return super().to(*args, **kwargs)


def _resident_manager(
    model,
    *,
    num_layers,
    prefetch_size=1,
    resident_layers=0,
    residency_policy=RESIDENCY_POLICY_LEADING,
    residency_lifetime=RESIDENCY_LIFETIME_STAGE,
):
    return LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=num_layers,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=prefetch_size,
        resident_layers=resident_layers,
        residency_policy=residency_policy,
        residency_lifetime=residency_lifetime,
    )


def _arm_residency(manager):
    """Mimic the first-layer pre-hook: arm the resident set, then pin it."""
    manager._activate_residency()
    manager.prepare_for_next_req(non_blocking=False)


def test_resident_layers_stay_pinned_until_stage_teardown(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(4), num_layers=4, prefetch_size=1, resident_layers=2
    )
    # The resident set is armed on the first forward, not at construction.
    assert manager._retained_layers == 0

    _arm_residency(manager)
    assert manager._retained_layers == 2
    assert {0, 1} <= manager._gpu_layers

    # A non-force release keeps the leading resident layers pinned across steps.
    manager.release_layer(0)
    manager.release_layer(1)
    assert {0, 1} <= manager._gpu_layers

    # force=True (teardown) overrides the retention.
    manager.release_layer(0, force=True)
    assert 0 not in manager._gpu_layers
    manager.release_all()  # ends the denoise stage: residents go too
    assert not manager._gpu_layers


def test_resident_layers_off_by_default_streams_everything(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(4), num_layers=4, prefetch_size=1, resident_layers=0
    )
    _arm_residency(manager)

    assert manager._retained_layers == 0
    assert manager.holds_residents is False

    manager.prefetch_layer(2, non_blocking=False)
    manager.release_layer(2)  # no residents -> released like plain streaming
    assert 2 not in manager._gpu_layers


class _UnevenComponent(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self) -> None:
        super().__init__()
        # fp32 layers of 16, 32, 48 and 64 bytes, each one consolidated buffer
        self.blocks = torch.nn.ModuleList(
            torch.nn.Linear(4, out_features, bias=False)
            for out_features in (1, 2, 3, 4)
        )
        self.non_layer = torch.nn.Parameter(torch.ones(2))


def _fake_pinned_host(monkeypatch):
    """CPU-only torch cannot pin; stand in for it and book against the budget."""

    def pinned_empty(*size, dtype, stride=None):
        if stride is None:
            return torch.empty(*size, dtype=dtype)
        return torch.empty_strided(size[0], stride, dtype=dtype)

    monkeypatch.setattr(mapped_weights, "_pinned_empty", pinned_empty)
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_are_redundant", lambda: False
    )


def _pin_tier_manager(
    monkeypatch,
    model,
    *,
    layers_attr_str="blocks",
    budget,
    pin_during_init=True,
    pin_cpu_memory=True,
):
    _patch_fake_device(monkeypatch)
    _fake_pinned_host(monkeypatch)
    return LayerwiseOffloadManager(
        model=model,
        layers_attr_str=layers_attr_str,
        num_layers=len(dict(model.named_modules())[layers_attr_str]),
        enabled=True,
        pin_cpu_memory=pin_cpu_memory,
        pin_budget=budget,
        prefetch_size=1,
        pin_during_initialization=pin_during_init,
    )


@pytest.mark.parametrize(
    "resident_layers, prefetch_size, resident_bytes, managed_peak",
    [
        (0, 1, 0, 48 + 64),
        (0, 2, 0, 160),
        (1, 1, 16, 16 + 48 + 64),
        (1, 2, 16, 160),
        (4, 1, 160, 160),  # nothing streams
    ],
)
def test_planner_runtime_bytes_read_a_real_manager(
    monkeypatch, resident_layers, prefetch_size, resident_bytes, managed_peak
):
    _patch_fake_device(monkeypatch)
    module = _UnevenComponent()
    manager = LayerwiseOffloadManager(
        model=module,
        layers_attr_str="blocks",
        num_layers=4,
        enabled=True,
        pin_cpu_memory=False,
        prefetch_size=prefetch_size,
        resident_layers=resident_layers,
    )
    module.layerwise_offload_managers = [manager]

    assert manager.layer_weight_bytes() == {0: 16, 1: 32, 2: 48, 3: 64}
    assert manager.layer_host_store_bytes() == manager.layer_weight_bytes()
    assert manager.offloaded_weight_bytes() == 160
    assert manager.resident_weight_bytes() == resident_bytes
    assert manager.peak_managed_device_weight_bytes() == managed_peak

    if resident_layers == 0 and prefetch_size == 2:
        # With a strided layout only two successors overlap the current layer.
        assert (
            manager.peak_managed_device_weight_bytes(
                residency_policy=RESIDENCY_POLICY_STRIDED
            )
            == 32 + 48 + 64
        )

    # These hooks run after prefetch but before the manager's release hook.
    live_bytes = []

    def record_live_weights(block, inputs):
        sizes = manager.layer_weight_bytes()
        live_bytes.append(sum(sizes[i] for i in manager._gpu_layers))

    for block in module.blocks:
        block.register_forward_pre_hook(record_live_weights)
    for block in module.blocks:
        block(torch.ones(1, 4))
    assert max(live_bytes) == managed_peak
    # the non-layer parameter is always on the device
    assert component_runtime_weight_bytes({"transformer": module}) == {
        "transformer": 8 + managed_peak
    }


class _PaddedComponent(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3)])


def test_planner_keeps_layer_alignment_padding_inside_the_managed_bytes(monkeypatch):
    """The planner subtracts the managed bytes from a storage-based footprint and
    adds the device peak back, so both must count the same aligned host stores."""
    _patch_fake_device(monkeypatch)
    module = _PaddedComponent()
    manager = LayerwiseOffloadManager(
        model=module,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=False,
        resident_layers=1,
    )
    module.layerwise_offload_managers = [manager]

    # 36 bytes of weight, 28 bytes of alignment, then a 12-byte bias
    assert manager.layer_weight_bytes() == {0: 76}
    assert component_runtime_weight_bytes({"transformer": module}) == {
        "transformer": 76
    }


def test_offloaded_weight_bytes_counts_mapped_and_strided_entries():
    # a mapped weight (left on the checkpoint) and a strided copy have no
    # consolidated-buffer slot, so they are counted from their own tensors
    manager = SimpleNamespace(
        _weight_metadata={0: {}},
        _consolidated_cpu_weights={
            0: {torch.bfloat16: torch.empty(8, dtype=torch.bfloat16)}
        },
        _strided_cpu_weights={0: {"blocks.0.c": torch.empty(4)}},
        _mapped_cpu_weights={
            0: {"blocks.0.b": torch.empty(2, 3, dtype=torch.bfloat16)}
        },
    )
    for name in ("layer_host_store_bytes", "layer_weight_bytes"):
        setattr(manager, name, getattr(LayerwiseOffloadManager, name).__get__(manager))
    total = LayerwiseOffloadManager.offloaded_weight_bytes(manager)
    assert total == 8 * 2 + 6 * 2 + 4 * 4


def test_residency_layout_switches_between_requests(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(8), num_layers=8, prefetch_size=1, resident_layers=2
    )
    host_stores = manager._consolidated_cpu_weights
    _arm_residency(manager)
    assert {0, 1} <= manager._gpu_layers

    assert manager.set_residency_layout(2, RESIDENCY_POLICY_LEADING) == (
        2,
        RESIDENCY_POLICY_LEADING,
    )
    assert {0, 1} <= manager._gpu_layers, "an unchanged layout releases nothing"

    previous = manager.set_residency_layout(3, RESIDENCY_POLICY_STRIDED)
    assert previous == (2, RESIDENCY_POLICY_LEADING)
    assert (manager.resident_layers, manager.residency_policy) == (
        3,
        RESIDENCY_POLICY_STRIDED,
    )
    assert manager._streamed_order == compute_streamed_layers(
        num_layers=8, resident_layers=3, policy=RESIDENCY_POLICY_STRIDED
    )
    assert manager._resident_set == frozenset(range(8)) - set(manager._streamed_order)
    # the new set loads on the next use; host stores are not rebuilt
    assert manager._residency_active is False
    assert not manager._gpu_layers
    assert manager._consolidated_cpu_weights is host_stores

    assert manager.set_residency_layout(99, RESIDENCY_POLICY_LEADING)[0] == 3
    assert manager.resident_layers == 8
    with pytest.raises(ValueError, match="unknown residency policy"):
        manager.set_residency_layout(1, "bogus")
    assert (manager.resident_layers, manager.residency_policy) == (
        8,
        RESIDENCY_POLICY_LEADING,
    )


def test_pinned_layers_switch_tiers_in_place(monkeypatch):
    layer_bytes = 60  # _DummyBlock: a 48-byte strided weight and a 12-byte bias
    budget = host_memory_budget.HostPinBudget(
        available_bytes=2 * layer_bytes, reserve_bytes=0
    )
    manager = _pin_tier_manager(monkeypatch, _MultiBlockModel(4), budget=budget)
    expected = {
        name: (tensor.clone(), tensor.stride())
        for name, tensor in manager.iter_cpu_weights()
    }
    # streamed layers claim the budget first, in streamed order
    assert manager.pinned_layer_indices() == (0, 1)
    assert manager.pinnable_layer_indices() == (0, 1, 2, 3)
    assert manager.pinned_host_weight_bytes() == 2 * layer_bytes
    assert budget.committed_bytes == 2 * layer_bytes

    assert manager.set_pinned_layers([3]) == (0, 1)
    gc.collect()
    assert manager.pinned_layer_indices() == (3,)
    assert budget.committed_bytes == layer_bytes

    with pytest.raises(MemoryError, match="host pin budget"):
        manager.set_pinned_layers([0, 1, 2])
    gc.collect()
    assert manager.pinned_layer_indices() == (3,), "a failed switch rolls back"
    assert budget.committed_bytes == layer_bytes

    with pytest.raises(ValueError, match="non-pinnable"):
        manager.set_pinned_layers([7])

    with torch.device("meta"):
        assert manager.set_pinned_layers(()) == (3,)
    assert all(t.device.type == "cpu" for _, t in manager.iter_cpu_weights())
    gc.collect()
    assert budget.committed_bytes == 0
    for name, tensor in manager.iter_cpu_weights():
        value, stride = expected[name]
        assert torch.equal(tensor, value)
        assert tensor.stride() == stride


def test_pin_switch_holds_shared_quota_through_rollback(monkeypatch):
    budget = host_memory_budget.HostPinBudget(available_bytes=60, reserve_bytes=0)
    manager = _pin_tier_manager(monkeypatch, _MultiBlockModel(3), budget=budget)
    repack = manager._repack_layer_host_store
    attempts = []

    def try_acquire():
        lock = budget.transaction()
        if lock.acquire(blocking=False):
            lock.release()
            return True
        return False

    with ThreadPoolExecutor(max_workers=1) as other:

        def observe(idx, *, pinned):
            if pinned:
                attempts.append((idx, other.submit(try_acquire).result()))
            repack(idx, pinned=pinned)

        monkeypatch.setattr(manager, "_repack_layer_host_store", observe)
        with pytest.raises(MemoryError):
            manager.set_pinned_layers((1, 2))
        assert attempts == [(1, False), (0, False)]
        assert other.submit(try_acquire).result()
    assert manager.pinned_layer_indices() == (0,)
    assert budget.committed_bytes == 60


def test_runtime_pinning_respects_disabled_pin_cpu_memory(monkeypatch):
    budget = host_memory_budget.HostPinBudget(available_bytes=1 << 20, reserve_bytes=0)
    manager = _pin_tier_manager(
        monkeypatch, _MultiBlockModel(2), budget=budget, pin_cpu_memory=False
    )
    assert manager.pinnable_layer_indices() == ()
    with pytest.raises(ValueError, match="non-pinnable"):
        manager.set_pinned_layers([0])
    assert manager.pinned_layer_indices() == ()
    assert budget.committed_bytes == 0


def _one_layer_component(monkeypatch, budget, *, pinned):
    module = _ResidentComponent(1)
    module.layerwise_offload_managers = [
        _pin_tier_manager(monkeypatch, module, budget=budget, pin_during_init=pinned)
    ]
    return module


@pytest.mark.parametrize("to_cpu", [False, True])
def test_removing_layerwise_offload_gives_the_pin_allowance_back(monkeypatch, to_cpu):
    """Teardown returns the HostPin allowance, not just the host stores.

    A placement configured during apply owns pins that the cross-component
    release pass never saw, so rolling it back is the only thing that can
    return them. Dropping the host stores without crediting the ledger leaves
    the bytes spent for the life of the worker.
    """
    budget = host_memory_budget.HostPinBudget(available_bytes=1 << 20, reserve_bytes=0)
    module = _one_layer_component(monkeypatch, budget, pinned=True)
    assert budget.committed_bytes > 0

    module.remove_layerwise_offload(to_cpu=to_cpu)

    assert budget.committed_bytes == 0


def test_pin_during_initialization_false_leaves_every_layer_pageable(monkeypatch):
    budget = host_memory_budget.HostPinBudget(available_bytes=1 << 20, reserve_bytes=0)
    manager = _pin_tier_manager(
        monkeypatch, _MultiBlockModel(2), budget=budget, pin_during_init=False
    )
    assert manager.pinned_layer_indices() == ()
    assert manager.pinnable_layer_indices() == (0, 1)
    assert budget.committed_bytes == 0
    assert manager.pin_budget is budget


def test_module_layout_and_pins_apply_to_every_group_or_none(monkeypatch):
    layer_bytes = 60
    budget = host_memory_budget.HostPinBudget(
        available_bytes=2 * layer_bytes, reserve_bytes=0
    )
    module = _MultiGroupComponent()
    module.layerwise_offload_managers = [
        _pin_tier_manager(
            monkeypatch,
            module,
            layers_attr_str=layers_attr_str,
            budget=budget,
            pin_during_init=False,
        )
        for layers_attr_str in module.layer_names
    ]

    previous = module.set_layerwise_residency_layout(
        (1, 2), (RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_STRIDED)
    )
    assert previous == ((0, 0), (RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_LEADING))
    with pytest.raises(ValueError, match="unknown residency policy"):
        module.set_layerwise_residency_layout(
            (0, 0), (RESIDENCY_POLICY_LEADING, "bogus")
        )
    # the first group changed before the second failed, and was restored
    assert module.layerwise_residency_policies() == (
        RESIDENCY_POLICY_LEADING,
        RESIDENCY_POLICY_STRIDED,
    )
    assert [m.resident_layers for m in module.layerwise_offload_managers] == [1, 2]
    with pytest.raises(ValueError, match="group count"):
        module.set_layerwise_residency_layout((0,), (RESIDENCY_POLICY_LEADING,))
    module.set_layerwise_residency_layout(*previous)
    assert [m.resident_layers for m in module.layerwise_offload_managers] == [0, 0]

    assert module.set_layerwise_pinned_layers(((), (0, 1))) == ((), ())
    second = module.layerwise_offload_managers[1]
    with patch.object(second, "_repack_layer_host_store") as repack:
        for invalid in ((0, False), (1, True), (0, 0.0), (9,)):
            with pytest.raises(ValueError):
                module.set_layerwise_pinned_layers(((), invalid))
            with pytest.raises(ValueError):
                module.release_layerwise_pins_outside(((), invalid))
        repack.assert_not_called()
    assert module.layerwise_pinned_layers() == ((), (0, 1))

    # the large group hands one layer's allowance to the small group: releasing
    # first is what lets the small group, applied first, fit the full budget
    assert module.set_layerwise_pinned_layers(((0,), (1,))) == ((), (0, 1))
    assert module.layerwise_pinned_layers() == ((0,), (1,))
    gc.collect()
    assert budget.committed_bytes == 2 * layer_bytes

    with pytest.raises(MemoryError):
        module.set_layerwise_pinned_layers(((0,), (0, 1, 2)))
    gc.collect()
    assert module.layerwise_pinned_layers() == ((0,), (1,))
    assert budget.committed_bytes == 2 * layer_bytes

    module.release_layerwise_pins_outside(((), (1, 2)))
    assert module.layerwise_pinned_layers() == ((), (1,))
    module.set_layerwise_pinned_layers(((), ()))
    gc.collect()
    assert budget.committed_bytes == 0


def test_group_layout_rollback_restores_next_forward(monkeypatch):
    _patch_fake_device(monkeypatch)
    module = _MultiGroupComponent()
    module.small_blocks = torch.nn.ModuleList(
        [_OrderedLinearLayer(scale) for scale in (2.0, 3.0, 4.0)]
    )
    module.layerwise_offload_managers = [
        LayerwiseOffloadManager(
            model=module,
            layers_attr_str=name,
            num_layers=3,
            enabled=True,
            pin_cpu_memory=False,
            prefetch_size=1,
            resident_layers=1,
        )
        for name in module.layer_names
    ]
    first = module.layerwise_offload_managers[0]
    hooks = tuple(first._forward_hooks)

    def forward():
        hidden = torch.ones(1, 2)
        for block in module.small_blocks:
            hidden = block(hidden)
        return hidden

    expected = forward()
    assert torch.equal(expected, torch.full_like(expected, 24.0))
    resident = first._resident_set
    assert resident and resident <= first._gpu_layers
    with pytest.raises(ValueError, match="unknown residency policy"):
        module.set_layerwise_residency_layout(
            (2, 0), (RESIDENCY_POLICY_STRIDED, "bogus")
        )
    assert not first._gpu_layers
    assert torch.equal(forward(), expected)
    assert hooks and tuple(first._forward_hooks) == hooks
    assert first._resident_set == resident
    assert resident <= first._gpu_layers


def _check_uneven_dtensor_rewrap(rank, rendezvous):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        full = torch.arange(15.0).view(3, 5).t()
        shard = full.chunk(2, dim=0)[rank]
        target = DTensor.from_local(
            shard, mesh, [Shard(0)], shape=full.shape, stride=full.stride()
        )
        placeholder = LayerwiseOffloadManager._wrap_for_target(
            None, target, torch.empty(1)
        )
        wrapped = LayerwiseOffloadManager._wrap_for_target(
            None, placeholder, shard.clone()
        )
        assert wrapped.shape == full.shape
        assert wrapped.stride() == full.stride()
        assert wrapped.placements == target.placements
        assert torch.equal(wrapped.to_local(), shard)
    finally:
        dist.destroy_process_group()


def test_uneven_dtensor_rewrap_preserves_global_layout(tmp_path):
    mp.spawn(
        _check_uneven_dtensor_rewrap,
        args=((tmp_path / "uneven").as_uri(),),
        nprocs=2,
    )


def _check_dtensor_rewrap_issues_no_collective(_rank, rendezvous):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate
    from torch.distributed.tensor import _api as dtensor_api

    dist.init_process_group("gloo", init_method=rendezvous, rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        target = DTensor.from_local(torch.arange(4.0), mesh, [Replicate()])
        replacement = torch.arange(4.0) + 10
        with (
            patch.object(dtensor_api, "check_tensor_meta") as meta_check,
            patch.object(dtensor_api, "mesh_broadcast") as broadcast,
        ):
            wrapped = LayerwiseOffloadManager._wrap_for_target(
                None, target, replacement
            )
            assert (meta_check.call_count, broadcast.call_count) == (0, 0)
            # the spies do see the collectives of a checked wrap
            DTensor.from_local(replacement, mesh, [Replicate()], run_check=True)
            assert (meta_check.call_count, broadcast.call_count) == (1, 1)
        assert isinstance(wrapped, DTensor)
        assert wrapped.placements == target.placements
        assert torch.equal(
            LayerwiseOffloadManager._to_local_tensor(wrapped), replacement
        )
    finally:
        dist.destroy_process_group()


def test_dtensor_layer_store_is_wrapped_without_a_collective(tmp_path):
    """Re-wrapping a layer's local tensor happens on every prefetch and release,
    so it must not run the cross-rank metadata check or replicate broadcast."""
    mp.spawn(
        _check_dtensor_rewrap_issues_no_collective,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=1,
    )


def test_prepare_for_next_req_repins_residents(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(6), num_layers=6, prefetch_size=1, resident_layers=3
    )
    _arm_residency(manager)
    manager.release_all()
    assert not manager._gpu_layers

    # The next denoise re-pins the resident set (union of prefetch window + residents).
    manager.prepare_for_next_req(non_blocking=False)
    assert {0, 1, 2} <= manager._gpu_layers


def test_release_after_use_defaults_to_the_old_release_all(monkeypatch):
    """The rename must not move anything: `release_after_use()` == the previous call.

    `finish_use` used to call `release_all()` unconditionally. It now says
    `release_after_use()`, and with the default argument that has to clear exactly the
    same layers, or this refactor is a behaviour change wearing a new name.
    """
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(6), num_layers=6, prefetch_size=1, resident_layers=3
    )
    _arm_residency(manager)
    manager.prepare_for_next_req(non_blocking=False)
    assert manager._gpu_layers

    manager.release_after_use()
    assert not manager._gpu_layers
    assert manager._first_pass is True


def test_release_all_still_drops_everything(monkeypatch):
    """`release_all` keeps its literal contract for the full-reset callers.

    `enable_offload` syncs to CPU and expects nothing left on the device; it
    must not inherit the resident-set exemption.
    """
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(6), num_layers=6, prefetch_size=1, resident_layers=3
    )
    _arm_residency(manager)
    manager.prepare_for_next_req(non_blocking=False)

    manager.release_all()
    assert not manager._gpu_layers
    assert manager._first_pass is True


def test_release_after_use_can_keep_the_resident_set(monkeypatch):
    """`keep_resident` is the whole point of naming the two calls apart.

    A component whose use is one forward pass has its resident set prefetched
    at the start of the use and dropped at the end, so `resident_layers` buys
    it nothing. Measured on Qwen-Image-2.1 / RTX 5090:
    `--layerwise-resident-layers text_encoder=0.8` logs `resident=53/66` and
    moves neither memory nor latency.
    """
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(6), num_layers=6, prefetch_size=1, resident_layers=3
    )
    _arm_residency(manager)
    manager.prepare_for_next_req(non_blocking=False)

    manager.release_after_use(keep_resident=True)
    assert set(manager._gpu_layers) == set(manager._retained_set)
    # Those layers never left the device, so the next use must not re-do the
    # sequential first pass that exists for evicted pages.
    assert manager._first_pass is False


def test_release_after_use_keeps_nothing_when_no_residents_are_configured(monkeypatch):
    """`keep_resident` with an empty resident set is still a full release."""
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(6), num_layers=6, prefetch_size=1, resident_layers=0
    )
    manager.prefetch_layer(0, non_blocking=False)
    manager.prefetch_layer(1, non_blocking=False)
    assert manager._gpu_layers

    manager.release_after_use(keep_resident=True)
    assert not manager._gpu_layers


def _record_prepare(manager, monkeypatch):
    """Log the order of prefetches and stream waits inside prepare_for_next_req.

    The order is the contract: prepare_for_next_req runs from the layer-0
    pre-hook on every denoise step, so anything issued before the blocking
    wait_stream is something the compute stream will sit and wait for.
    """
    log: list = []
    original = manager.prefetch_layer

    def spy(layer_idx, non_blocking=True):
        log.append(("prefetch", layer_idx, non_blocking))
        return original(layer_idx, non_blocking=non_blocking)

    class _RecordingStream(_FakeStream):
        def wait_stream(self, _stream) -> None:
            log.append(("wait_stream",))

    monkeypatch.setattr(manager, "prefetch_layer", spy)
    monkeypatch.setattr(
        _FakeDeviceModule, "current_stream", staticmethod(_RecordingStream)
    )
    return log


def test_blocking_prepare_waits_for_residents_only(monkeypatch):
    # Regression: the head of the stream used to be issued before the
    # wait_stream. wait_stream drains the whole copy stream, so under `leading`
    # that made every denoise step block on layer `resident_layers` -- a full
    # transfer that is not needed for another `resident_layers` layers, while
    # layer 0 was already pinned. Costs one layer transfer per step on the
    # default path, which is the path nobody passes a flag to get.
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(6), num_layers=6, prefetch_size=1, resident_layers=3
    )
    _arm_residency(manager)
    manager.release_all()

    log = _record_prepare(manager, monkeypatch)
    manager.prepare_for_next_req(non_blocking=False)

    wait = log.index(("wait_stream",))
    before = [entry for entry in log[:wait] if entry[0] == "prefetch"]
    after = [entry for entry in log[wait:] if entry[0] == "prefetch"]
    assert [entry[1] for entry in before] == [0, 1, 2]
    assert all(entry[2] is False for entry in before)
    # Layer 3 is the first streamed layer, and it is issued after the wait and
    # asynchronously, so the pre-hook's own wait_event is what blocks on it.
    assert [entry[1] for entry in after] == [3]
    assert all(entry[2] is True for entry in after)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA",
)
def test_released_layer_stays_mapped_until_compute_finishes():
    # expandable segments are unmapped without a device-wide wait
    settings = torch._C._accelerator_getAllocatorSettings()
    parts = [part.strip() for part in settings.split(",") if part.strip()]
    others = [part for part in parts if not part.startswith("expandable_segments:")]
    torch._C._accelerator_setAllocatorSettings(
        ",".join([*others, "expandable_segments:True"])
    )
    try:
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(4096, 4096) for _ in range(2)]
        )
        manager = _resident_manager(model, num_layers=2)
        busy = torch.zeros(1 << 28, device="cuda")
        # a cached block of the compute stream would hide a missing wait
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved()
        for _ in range(500):
            busy.add_(1)
        manager.release_layer(0)
        torch.cuda.empty_cache()
        assert torch.cuda.memory_reserved() < reserved
        assert torch.cuda.current_stream().query()
    finally:
        has_expandable = len(others) != len(parts)
        restore = (
            settings
            if has_expandable
            else ",".join([*others, "expandable_segments:False"])
        )
        torch._C._accelerator_setAllocatorSettings(restore)


def test_warmup_prepare_prefetches_the_layer_that_runs_first(monkeypatch):
    # At load time residency is not armed yet, so there is no resident set and
    # the forward will start at layer 0 whatever the policy says. Deriving the
    # head of the stream from the policy here would warm layer
    # `resident_layers` under `leading`, i.e. not the one about to run.
    _patch_fake_device(monkeypatch)
    for policy in (RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_STRIDED):
        manager = _resident_manager(
            _MultiBlockModel(6),
            num_layers=6,
            prefetch_size=1,
            resident_layers=3,
            residency_policy=policy,
        )
        assert manager._head_of_stream() == [0], policy


def test_configure_resolves_residency_policy(monkeypatch):
    _patch_fake_device(monkeypatch)
    comp = _ResidentComponent(8)
    comp.configure_layerwise_offload(
        _server_args(dit_layerwise_residency_policy=RESIDENCY_POLICY_STRIDED)
    )
    assert comp.layerwise_offload_managers[0].residency_policy == (
        RESIDENCY_POLICY_STRIDED
    )


def test_configure_logs_component_start_and_completion(monkeypatch):
    _patch_fake_device(monkeypatch)
    logs = []
    timestamps = iter((10.0, 12.345))
    monkeypatch.setattr(
        mixin.logger,
        "info",
        lambda message, *args: logs.append(message % args),
    )
    monkeypatch.setattr(
        mixin,
        "perf_counter",
        lambda: next(timestamps),
    )

    comp = _ResidentComponent(8)
    comp.configure_layerwise_offload(
        _server_args(
            dit_offload_prefetch_size=2,
            dit_layerwise_resident_layers=3,
        ),
        component_name="transformer",
    )

    assert logs[0] == (
        "Configuring layerwise offload for transformer (_ResidentComponent): "
        "blocks (8 layers)"
    )
    # The lifetime in parentheses is the point of this line: `stage` says the
    # set is placed again every request, not kept for the server's lifetime.
    assert logs[-1] == (
        "Layerwise offload ready for transformer (_ResidentComponent) in 2.35s: "
        "groups=1, layers=8, prefetch/group=2, resident=3/8 (stage), policy=leading"
    )


def test_configure_offloads_all_layer_groups_before_moving_non_layers(monkeypatch):
    _patch_fake_device(monkeypatch)
    model = _MultiGroupComponent()
    initialization_order = []
    initialize_layer_weights = LayerwiseOffloadManager._initialize_layer_weights

    def record_initialization(manager):
        initialization_order.append(manager.layers_attr_str)
        initialize_layer_weights(manager)

    monkeypatch.setattr(
        LayerwiseOffloadManager,
        "_initialize_layer_weights",
        record_initialization,
    )

    model.configure_layerwise_offload(_server_args())

    assert initialization_order == ["large_blocks", "small_blocks"]
    assert [
        manager.layers_attr_str for manager in model.layerwise_offload_managers
    ] == ["small_blocks", "large_blocks"]
    assert len(model.to_parameter_shapes) == 1
    shapes_at_move = model.to_parameter_shapes[0]
    assert shapes_at_move["non_layer"] == (2,)
    for name, shape in shapes_at_move.items():
        if name != "non_layer":
            assert shape == (1,), name


def test_holds_residents_reflects_configuration(monkeypatch):
    _patch_fake_device(monkeypatch)
    resident = _resident_manager(_MultiBlockModel(3), num_layers=3, resident_layers=2)
    streaming = _resident_manager(_MultiBlockModel(3), num_layers=3, resident_layers=0)
    assert resident.holds_residents is True
    assert streaming.holds_residents is False


def test_is_resident_layerwise_module_detector():
    class _Comp(torch.nn.Module, LayerwiseOffloadableModuleMixin):
        pass

    comp = _Comp()
    comp.layerwise_offload_managers = [SimpleNamespace(holds_residents=True)]
    assert is_resident_layerwise_module(comp) is True

    comp.layerwise_offload_managers = [SimpleNamespace(holds_residents=False)]
    assert is_resident_layerwise_module(comp) is False


def test_configure_resolves_resident_layers_absolute(monkeypatch):
    _patch_fake_device(monkeypatch)
    comp = _ResidentComponent(8)
    comp.configure_layerwise_offload(_server_args(dit_layerwise_resident_layers=3))
    assert comp.layerwise_offload_managers[0].resident_layers == 3


def test_configure_resolves_resident_layers_ratio(monkeypatch):
    _patch_fake_device(monkeypatch)
    comp = _ResidentComponent(8)
    comp.configure_layerwise_offload(_server_args(dit_layerwise_resident_layers=0.5))
    # 0.5 * 8 = 4 leading layers resident
    assert comp.layerwise_offload_managers[0].resident_layers == 4


def test_auxiliary_layerwise_components_ignore_dit_tuning(monkeypatch):
    _patch_fake_device(monkeypatch)
    comp = _AuxiliaryResidentComponent(8)
    comp.configure_layerwise_offload(
        _server_args(
            dit_offload_prefetch_size=3,
            dit_layerwise_resident_layers=0.5,
        )
    )

    manager = comp.layerwise_offload_managers[0]
    assert manager.prefetch_size == 1
    assert manager.resident_layers == 0


class _MixinBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(9, dtype=torch.float32).reshape(3, 3)
        )
        self.bias = torch.nn.Parameter(torch.arange(3, dtype=torch.float32))


class _MixinModel(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_MixinBlock() for _ in range(3)])


def _configure_mixin_model(monkeypatch) -> _MixinModel:
    _patch_fake_device(monkeypatch)
    model = _MixinModel()
    model.configure_layerwise_offload(_server_args())
    assert is_layerwise_offloaded_module(model)
    return model


def test_streamed_parameters_opt_out_of_prepared_kernel_caches(monkeypatch):
    model = _configure_mixin_model(monkeypatch)
    manager = model.layerwise_offload_managers[0]
    parameters = dict(model.named_parameters())

    managed = {
        name for metadata in manager._weight_metadata.values() for name in metadata
    }
    assert managed
    assert all(
        getattr(parameters[name], "_sglang_layerwise_offloaded", False)
        for name in managed
    )


def test_disable_offload_short_circuits_residency_release(monkeypatch):
    """disable_offload() must make later layerwise calls no-ops.

    Regression test: a ComponentResidencyManager strategy built while the
    module was offloaded (the offload_during_compile window) keeps calling
    release_all() on use-site switches. After disable_offload() removed the
    hooks, those releases replaced restored weights with (1,) placeholders
    that nothing ever swapped back in, crashing dual-DiT models (Wan2.2-A14B
    boundary experts, Ideogram-4 paired towers) on the first real request.
    """
    model = _configure_mixin_model(monkeypatch)
    model.disable_offload()

    assert not is_layerwise_offloaded_module(model)
    for name, param in model.named_parameters():
        assert tuple(param.shape) != (1,), name

    # The exact call path the residency strategy takes on use-site switches.
    LayerwiseOffloadStrategy().finish_use(
        model,
        ComponentUse(stage_name="test", component_name="transformer"),
        SimpleNamespace(),
    )
    model.prepare_for_next_req()
    for name, param in model.named_parameters():
        assert tuple(param.shape) != (1,), name


def test_finish_use_drops_residents_unless_the_use_says_otherwise(monkeypatch):
    """`retain_resident_layers` defaults off, so finish_use behaves as before.

    Every existing pipeline builds its uses without the flag, so this is the
    path they all take and it must keep releasing the resident set.
    """
    model = _configure_mixin_model(monkeypatch)
    released = []
    parked = []
    for manager in model.layerwise_offload_managers:
        manager.release_after_use = lambda *, keep_resident=False: released.append(
            keep_resident
        )
    model.park_non_layer_weights = lambda: parked.append(True)

    LayerwiseOffloadStrategy().finish_use(
        model,
        ComponentUse(stage_name="test", component_name="transformer"),
        SimpleNamespace(),
    )

    assert released and all(keep is False for keep in released)
    assert parked == [True]


def test_finish_use_keeps_residents_when_the_use_declares_it(monkeypatch):
    """The declaration reaches the manager, and parking is skipped with it.

    Parking pushes the component's non-layer weights to host; doing that right
    after deciding the room is available would undo the transfer being kept.
    """
    model = _configure_mixin_model(monkeypatch)
    released = []
    parked = []
    for manager in model.layerwise_offload_managers:
        manager.release_after_use = lambda *, keep_resident=False: released.append(
            keep_resident
        )
    model.park_non_layer_weights = lambda: parked.append(True)

    LayerwiseOffloadStrategy().finish_use(
        model,
        ComponentUse(
            stage_name="test",
            component_name="transformer",
            retain_resident_layers=True,
        ),
        SimpleNamespace(),
    )

    assert released and all(keep is True for keep in released)
    assert parked == []


def test_layerwise_mixed_dtype_uses_run_each_use_in_its_dtype(monkeypatch):
    """An I2V VAE encodes in fp32 and decodes in bf16. Layerwise must decode in
    bf16 as resident does, and no decode may round the fp32 weights a later
    encode streams."""
    _patch_fake_device(monkeypatch)
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "is_mps", lambda: False)
    comp = _ParkableResidentComponent(2)
    torch.manual_seed(0)
    with torch.no_grad():
        for param in comp.parameters():
            param.copy_(torch.randn_like(param))
    originals = {name: p.detach().clone() for name, p in comp.named_parameters()}
    comp.configure_layerwise_offload(_server_args())
    strategy = LayerwiseOffloadStrategy()
    strategy.keep_load_dtype = True
    uses = [
        ComponentUse("encode", "vae", target_dtype=torch.float32),
        ComponentUse("decode", "vae", target_dtype=torch.bfloat16),
    ]

    for use in uses * 2:
        strategy.prepare_for_use(comp, use, SimpleNamespace())
        for manager in comp.layerwise_offload_managers:
            for layer_idx in range(manager.num_layers):
                manager.prefetch_layer(layer_idx, non_blocking=False)
        for name, param in comp.named_parameters():
            assert torch.equal(param, originals[name].to(use.target_dtype)), name
            assert param.dtype == use.target_dtype, name
        strategy.finish_use(comp, use, SimpleNamespace())


class _TwoGroupLinearStack(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["first", "second"]

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(2)])
        self.second = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])

    def forward(self, x):
        for block in [*self.first, *self.second]:
            x = block(x)
        return x


@pytest.mark.parametrize("failing_group", [0, 1])
def test_failed_disable_offload_keeps_the_module_streaming(monkeypatch, failing_group):
    """A layer load that fails while disabling offload (e.g. a CUDA OOM) must
    leave every layer group streaming, so later forwards still produce outputs."""
    _patch_fake_device(monkeypatch)
    model = _TwoGroupLinearStack()
    x = torch.randn(2, 4)
    expected = model(x)
    model.configure_layerwise_offload(_server_args())
    manager = model.layerwise_offload_managers[failing_group]

    def _oom():
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(manager, "load_all_layers", _oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        model.disable_offload()

    assert torch.equal(model(x), expected)
    assert all(manager.enabled for manager in model.layerwise_offload_managers)


def test_failed_disable_releases_partially_bound_layer(monkeypatch):
    _patch_fake_device(monkeypatch)
    model = _TwoGroupLinearStack()
    block = model.first[1]
    block.weight = torch.nn.Parameter(block.weight.detach().t())
    block.other = torch.nn.Parameter(torch.ones(4, 4).t())
    x = torch.randn(2, 4)
    expected = model(x)
    model.configure_layerwise_offload(_server_args())
    manager = model.layerwise_offload_managers[0]
    manager.release_all()
    original = torch.empty_strided
    allocations = 0

    def fail_second_allocation(*args, **kwargs):
        nonlocal allocations
        allocations += 1
        if allocations == 2:
            assert block.weight.numel() == 16
            raise RuntimeError("second strided allocation")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty_strided", fail_second_allocation)
        with pytest.raises(RuntimeError, match="second strided allocation"):
            model.disable_offload()

    assert block.weight.numel() == block.other.numel() == 1
    assert not manager._gpu_layers
    assert torch.equal(model(x), expected)


def test_failed_disable_does_not_retry_failed_courier(monkeypatch):
    _patch_fake_device(monkeypatch)
    model = _TwoGroupLinearStack()
    x = torch.randn(2, 4)
    expected = model(x)
    model.configure_layerwise_offload(_server_args())
    manager = model.layerwise_offload_managers[1]
    collected = []

    def collect(index):
        collected.append(index)
        raise RuntimeError("courier failed")

    def fail_load():
        manager._mapped_courier = SimpleNamespace(
            pending=lambda index: True,
            collect=collect,
            close=lambda: None,
            stats={
                "layers": 0,
                "direct_read_bytes": 0,
                "cached_layers": 0,
                "probes": 0,
                "probe_fraction_sum": 0.0,
            },
        )
        manager._courier_inflight.add(1)
        raise RuntimeError("original allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "load_all_layers", fail_load)
        patch.setattr(
            manager, "prefetch_layer", lambda *a, **kw: pytest.fail("retried transfer")
        )
        with pytest.raises(RuntimeError, match="original allocation failure"):
            model.disable_offload()

    assert collected == [1]
    assert not manager._courier_inflight
    assert manager._mapped_courier is None
    assert torch.equal(model(x), expected)


def test_lora_context_re_enables_targets_disabled_before_a_failure(monkeypatch):
    """When disabling offload fails on one LoRA target, the targets already
    disabled must be re-armed rather than left resident with offload off."""
    _patch_fake_device(monkeypatch)
    modules = {
        name: _TwoGroupLinearStack() for name in ("transformer", "transformer_2")
    }
    for module in modules.values():
        module.configure_layerwise_offload(_server_args())
    pipeline = SimpleNamespace(modules=modules)
    pipeline._lora_module = LoRAPipeline._lora_module.__get__(pipeline)

    def _oom():
        raise RuntimeError("CUDA out of memory")

    failing = modules["transformer_2"].layerwise_offload_managers[0]
    monkeypatch.setattr(failing, "load_all_layers", _oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        with LoRAPipeline._temporarily_disable_offload(
            pipeline, target="all", use_module_names_only=True
        ):
            pass

    first = modules["transformer"]
    assert all(manager.enabled for manager in first.layerwise_offload_managers)
    assert all(manager._forward_hooks for manager in first.layerwise_offload_managers)


def test_enable_offload_rearms_after_disable(monkeypatch):
    model = _configure_mixin_model(monkeypatch)
    # blocks[2] holds a placeholder right after configure; the real values are
    # what _MixinBlock was constructed with.
    original = torch.arange(9, dtype=torch.float32).reshape(3, 3)

    model.disable_offload()
    assert not is_layerwise_offloaded_module(model)

    model.enable_offload()
    assert is_layerwise_offloaded_module(model)

    manager = model.layerwise_offload_managers[0]
    manager.release_layer(2)
    assert tuple(model.blocks[2].weight.shape) == (1,)
    manager.prefetch_layer(2, non_blocking=False)
    assert torch.equal(model.blocks[2].weight.data, original)


def test_enable_offload_on_an_armed_model_keeps_one_set_of_hooks(monkeypatch):
    model = _configure_mixin_model(monkeypatch)
    (manager,) = model.layerwise_offload_managers
    hooks = list(manager._forward_hooks)

    model.enable_offload()

    assert manager._forward_hooks == hooks


# ---------------------------------------------------------------------------
# --dit-layerwise-residency-policy: which layers stay resident.
#
# `leading` keeps 0..r-1, so every transfer lands in one burst at the tail of
# the step. `strided` spreads them, so the same bytes move at 1/(n/(n-r)) of the
# peak rate and each transfer gets that many layers of compute to hide behind.
# That matters when the model also runs a collective per layer: measured on
# 8 GPUs the ulysses SendRecv total went 2589.7 -> 4016.0 ms once the DiT
# streamed, for identical collective volume.
# ---------------------------------------------------------------------------
def test_leading_policy_keeps_todays_prefix_layout():
    # Regression guard: `leading` is the default, and changing it would silently
    # re-time every existing deployment.
    for num_layers, resident in ((4, 2), (50, 35), (12, 1), (7, 6)):
        assert compute_streamed_layers(
            num_layers=num_layers,
            resident_layers=resident,
            policy=RESIDENCY_POLICY_LEADING,
        ) == tuple(range(resident, num_layers))


def test_strided_policy_layout_is_pinned_for_the_h3_dit():
    # 50 layers with 35 resident is the measured MiniMax-H3 operating point.
    # Pinned exactly so a later "simplification" of the ramp cannot quietly
    # change the schedule this policy exists to produce.
    assert compute_streamed_layers(
        num_layers=50, resident_layers=35, policy=RESIDENCY_POLICY_STRIDED
    ) == (0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37, 40, 43, 47)


def test_both_policies_partition_the_stack():
    for num_layers in range(1, 33):
        for resident in range(0, num_layers + 1):
            for policy in (RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_STRIDED):
                streamed = compute_streamed_layers(
                    num_layers=num_layers, resident_layers=resident, policy=policy
                )
                # Every layer is either streamed or resident, never both and
                # never neither -- a gap here would strand a layer with no
                # weights at forward time.
                assert len(streamed) == len(set(streamed)) == num_layers - resident
                assert set(streamed) <= set(range(num_layers))


def test_policies_agree_at_the_degenerate_ends():
    for num_layers in (1, 4, 50):
        for resident in (0, num_layers):
            assert compute_streamed_layers(
                num_layers=num_layers,
                resident_layers=resident,
                policy=RESIDENCY_POLICY_LEADING,
            ) == compute_streamed_layers(
                num_layers=num_layers,
                resident_layers=resident,
                policy=RESIDENCY_POLICY_STRIDED,
            )


def test_strided_release_keeps_the_spread_resident_set(monkeypatch):
    _patch_fake_device(monkeypatch)
    # 8 layers, 4 resident -> streams every other layer.
    manager = _resident_manager(
        _MultiBlockModel(8),
        num_layers=8,
        resident_layers=4,
        residency_policy=RESIDENCY_POLICY_STRIDED,
    )
    streamed = set(manager._streamed_order)
    resident = set(range(8)) - streamed
    assert streamed == {0, 2, 4, 6}

    _arm_residency(manager)
    for layer_idx in range(8):
        manager.prefetch_layer(layer_idx, non_blocking=False)
    for layer_idx in range(8):
        manager.release_layer(layer_idx)

    # Non-force release frees exactly the streamed layers, whatever their index.
    assert manager._gpu_layers == resident
    manager.release_all()
    assert not manager._gpu_layers


def test_next_streamed_skips_residents_and_wraps(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(8),
        num_layers=8,
        resident_layers=4,
        residency_policy=RESIDENCY_POLICY_STRIDED,
    )
    # Streamed = {0, 2, 4, 6}. From layer 1 the next transfer to issue is 2, not
    # 1+1 handled as "the following index" -- under this policy the immediate
    # successor is usually resident and prefetching it would be a no-op.
    assert manager._next_streamed(after=1, count=1) == [2]
    assert manager._next_streamed(after=2, count=2) == [4, 6]
    # Past the last streamed layer it wraps into the next step.
    assert manager._next_streamed(after=6, count=2) == [0, 2]
    # -1 is the "before the step starts" probe used when priming.
    assert manager._next_streamed(after=-1, count=1) == [0]


class _RunnableBlockModel(torch.nn.Module):
    """Blocks that actually run, so the registered hooks fire for real."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_OrderedLinearLayer(1.0) for _ in range(n)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_background_copies_deliver_current_host_weights(monkeypatch):
    """A layer runs on its complete host weights, even updated before its copy is joined."""
    monkeypatch.setattr(staged_weights, "_SLOT_BYTES", 1 << 16)
    reference = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024) for _ in range(4)])
    # a transposed weight keeps its own strided host buffer
    reference[1].weight.data = reference[1].weight.data.t().contiguous().t()
    model = torch.nn.Module()
    model.blocks = copy.deepcopy(reference)
    reference.cuda()
    with torch.inference_mode():
        manager = LayerwiseOffloadManager(
            model=model,
            layers_attr_str="blocks",
            num_layers=4,
            enabled=True,
            pin_cpu_memory=False,
            background_copy=True,
        )
        hidden = torch.randn(8, 1024, device="cuda")
        for _ in range(3):
            assert torch.equal(model.blocks(hidden), reference(hidden))
            # the forward leaves the first layer's copy for the next one in flight
            assert 0 in manager._staged_copies
            assert is_offload_placeholder(model.blocks[0].weight)
            update = torch.randn(1024, 1024)
            manager.update_cpu_weights({"blocks.0.weight": update})
            reference[0].weight.copy_(update)
        manager.set_use_dtype(torch.bfloat16)
        reference.bfloat16()
        hidden = hidden.bfloat16()
        for _ in range(2):
            assert torch.equal(model.blocks(hidden), reference(hidden))
            # models read the dtype while the first layer is still in flight
            assert 0 in manager._staged_copies
            assert model.blocks[0].weight.dtype == torch.bfloat16
        manager.load_all_layers()
        manager.remove_forward_hooks()
        assert torch.equal(model.blocks(hidden), reference(hidden))


def test_strided_forward_leaves_exactly_the_resident_set(monkeypatch):
    _patch_fake_device(monkeypatch)
    model = _RunnableBlockModel(8)
    manager = _resident_manager(
        model,
        num_layers=8,
        resident_layers=4,
        residency_policy=RESIDENCY_POLICY_STRIDED,
    )

    hidden = torch.ones(1, 2)
    for _ in range(2):  # two denoise steps: residents must survive the first
        for layer in model.blocks:
            hidden = layer(hidden)

    # The pre-hook on layer 0 arms residency and primes; the post-hooks release
    # only streamed layers. After two full steps the GPU should hold the
    # resident set plus whatever the prefetch window pulled in ahead.
    resident = set(range(8)) - set(manager._streamed_order)
    assert resident <= manager._gpu_layers
    assert len(manager._gpu_layers) <= len(resident) + manager.prefetch_size


class _FileBackedBlock(torch.nn.Module):
    """A block whose weight is a view into a file, as a loaded checkpoint is."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__()
        path.write_bytes(b"\x00" * (64 * 4))
        mapped = torch.from_file(str(path), shared=True, size=64, dtype=torch.float32)
        self.weight = torch.nn.Parameter(mapped.reshape(8, 8), requires_grad=False)


class _TransposedFileBackedBlock(torch.nn.Module):
    """A mapped weight whose layout is not contiguous, as an FP8 weight is."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__()
        path.write_bytes(b"\x00" * (64 * 4))
        mapped = torch.from_file(str(path), shared=True, size=64, dtype=torch.float32)
        self.weight = torch.nn.Parameter(mapped.reshape(8, 8).t(), requires_grad=False)


class _FileBackedModel(torch.nn.Module):
    def __init__(
        self,
        path: pathlib.Path,
        num_blocks: int = 1,
        block_cls=_FileBackedBlock,
    ) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [block_cls(path.with_name(f"{path.name}.{i}")) for i in range(num_blocks)]
        )


# one _FileBackedBlock weight: 64 float32
_BLOCK_BYTES = 64 * 4


class _MixedBlock(torch.nn.Module):
    """A block that is half checkpoint view, half anonymous memory -- the shape
    of a layer whose qkv was fused at load while the rest stayed mapped."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__()
        path.write_bytes(b"\x00" * (64 * 4))
        mapped = torch.from_file(str(path), shared=True, size=64, dtype=torch.float32)
        self.weight = torch.nn.Parameter(mapped.reshape(8, 8), requires_grad=False)
        self.fused = torch.nn.Parameter(
            torch.zeros(8, 8, dtype=torch.float32), requires_grad=False
        )


def test_mapped_layers_ship_through_the_courier(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    model = manager.model
    # the manager has already swapped the parameter for a placeholder; the
    # checkpoint file itself holds zeros, so that is the expected content
    expected = torch.zeros(8, 8)

    manager.prefetch_layer(0, non_blocking=True)
    assert 0 in manager._courier_inflight, "an async prefetch hands the layer over"
    assert 0 not in manager._gpu_layers, (
        "the layer is not ready until its tensors are bound on this thread"
    )

    manager.prefetch_layer(0, non_blocking=False)
    assert 0 in manager._gpu_layers and not manager._courier_inflight
    assert torch.equal(model.blocks[0].weight.detach().cpu(), expected), (
        "the bytes that went through the courier's slot must be the checkpoint's"
    )


def test_collected_mapped_weights_record_the_compute_stream(monkeypatch):
    """Courier tensors must stay live until their compute-stream kernels finish."""
    compute_stream = _FakeStream()
    recorded_streams = []
    gpu_tensor = SimpleNamespace(
        device=torch.device("cuda"), record_stream=recorded_streams.append
    )
    monkeypatch.setattr(
        _FakeDeviceModule, "current_stream", staticmethod(lambda: compute_stream)
    )
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )

    manager = object.__new__(LayerwiseOffloadManager)
    target = torch.nn.Parameter(torch.zeros(1))
    manager._mapped_courier = SimpleNamespace(
        collect=lambda _layer_idx: (_FakeEvent(), {"weight": gpu_tensor})
    )
    manager._named_parameters = {"weight": target}
    manager._named_buffers = {}
    manager._wrap_for_target = lambda _target, _tensor: target.data
    manager._courier_inflight = {0}
    manager._gpu_layers = set()

    manager._collect_mapped_layer(0)

    assert recorded_streams == [compute_stream]


def test_the_courier_kill_switch_forces_the_synchronous_path(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    # The switch is read when the courier would first be built, and
    # initialization itself prefetches -- so set it before the manager exists,
    # the way a deployment sets it before starting the server.
    monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER", "1")
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    manager.release_all()
    manager.prefetch_layer(0, non_blocking=True)
    assert not manager._courier_inflight and manager._mapped_courier is None
    assert 0 in manager._gpu_layers, (
        "with the courier disabled the direct synchronous path serves the layer"
    )


def test_release_all_drains_the_courier(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    manager.prefetch_layer(0, non_blocking=True)

    manager.release_all()

    assert not manager._courier_inflight
    assert not manager._gpu_layers
    courier = manager._mapped_courier
    assert courier is not None and not courier._results, (
        "an uncollected layer would keep its device tensors alive inside the "
        "courier for the rest of the process"
    )


def test_a_broken_courier_falls_back_to_the_synchronous_copy(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    model = manager.model
    expected = torch.zeros(8, 8)

    manager.prefetch_layer(0, non_blocking=True)
    # the courier dies with the layer still in flight
    courier = manager._mapped_courier
    courier._broken = True
    with courier._ready:
        courier._results.pop(0, None)
        courier._pending.discard(0)
        courier._ready.notify_all()

    manager.prefetch_layer(0, non_blocking=False)

    assert 0 in manager._gpu_layers
    assert manager._mapped_courier is None, "a failed courier is retired"
    assert torch.equal(model.blocks[0].weight.detach().cpu(), expected)


class _MixedModel(torch.nn.Module):
    def __init__(self, path: pathlib.Path, num_blocks: int) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [_MixedBlock(path.with_name(f"{path.name}.{i}")) for i in range(num_blocks)]
        )


# one _MixedBlock: 64 float32 mapped + 64 float32 anonymous
_MIXED_BLOCK_BYTES = 2 * 64 * 4


def _mapped_manager(
    tmp_path,
    monkeypatch,
    *,
    available_gib=None,
    available_bytes=None,
    num_blocks=1,
    pin_budget_bytes=None,
    block_cls=_FileBackedBlock,
):
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    if available_bytes is None:
        available_bytes = int(available_gib * 1024**3)
    monkeypatch.setattr(
        host_memory_budget, "host_memory_available_bytes", lambda: available_bytes
    )
    model = _FileBackedModel(
        tmp_path / "weights.bin", num_blocks=num_blocks, block_cls=block_cls
    )
    return LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=num_blocks,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=(
            host_memory_budget.HostPinBudget(available_bytes=pin_budget_bytes)
            if pin_budget_bytes is not None
            else None
        ),
        prefetch_size=1,
    )


def test_weights_stay_on_the_mapping_when_copies_do_not_fit(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    # the reserve alone exceeds this, so no copy can be afforded
    manager = _mapped_manager(
        tmp_path, monkeypatch, available_gib=0.001, pin_budget_bytes=0
    )
    assert manager._mapped_cpu_weights[0], "expected the weight to stay mapped"
    assert manager._weight_metadata[0]["blocks.0.weight"]["mapped"] is True
    assert not manager._consolidated_cpu_weights.get(0)


def test_weights_are_copied_when_they_fit(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=64)
    assert not manager._mapped_cpu_weights[0], "a copy was affordable"
    assert manager._consolidated_cpu_weights[0]


def test_an_update_writes_in_place_only_into_a_copied_weight(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    copied = _mapped_manager(tmp_path, monkeypatch, available_gib=64)
    assert copied.cpu_weight_is_writable("blocks.0.weight")
    assert not copied.cpu_weight_is_writable("blocks.0.missing")
    (tmp_path / "mapped").mkdir()
    mapped = _mapped_manager(
        tmp_path / "mapped", monkeypatch, available_gib=0.001, pin_budget_bytes=0
    )
    assert not mapped.cpu_weight_is_writable("blocks.0.weight")


def test_an_update_never_writes_into_a_tensor_it_was_handed(tmp_path, monkeypatch):
    # GB10 reads a checkpoint through a read-only mapping, which a write faults
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.loader.readonly_safetensors import (
        load_safetensors_readonly,
    )

    manager = _mapped_manager(
        tmp_path, monkeypatch, available_gib=0.001, pin_budget_bytes=0
    )
    name = "blocks.0.weight"

    def checkpoint(value: float) -> torch.Tensor:
        path = tmp_path / f"{value}.safetensors"
        save_file({name: torch.full((8, 8), value)}, str(path))
        return load_safetensors_readonly(str(path))[name]

    def update(tensor: torch.Tensor) -> torch.Tensor:
        assert manager.update_cpu_weights({name: tensor}) == {name}
        return manager.get_cpu_weight(name)

    first = checkpoint(1.0)
    assert update(first).data_ptr() == first.data_ptr()
    assert not manager.cpu_weight_is_writable(name)
    assert manager.mapped_layer_bytes() == {0: _BLOCK_BYTES}
    # a caller's tensor, then a device one, replace the mapping
    anonymous = torch.full((8, 8), 2.0)
    assert update(anonymous).data_ptr() == anonymous.data_ptr()
    assert not manager.cpu_weight_is_writable(name)
    assert manager.mapped_layer_bytes() == {}
    if torch.cuda.is_available():
        own = update(torch.full((8, 8), 3.0, device="cuda"))
        assert manager.cpu_weight_is_writable(name)
        assert manager.mapped_layer_bytes() == {}
        assert update(torch.full((8, 8), 4.0, device="cuda")) is own
        own.fill_(5.0)
        assert update(own) is own and manager.cpu_weight_is_writable(name)
        assert manager.mapped_layer_bytes() == {}
    second = checkpoint(6.0)
    assert update(second).data_ptr() == second.data_ptr()
    assert not manager.cpu_weight_is_writable(name)
    assert manager.mapped_layer_bytes() == {0: _BLOCK_BYTES}
    assert torch.equal(update(torch.full((8, 8), 7.0)), torch.full((8, 8), 7.0))
    assert manager.mapped_layer_bytes() == {}
    assert torch.equal(first, torch.full((8, 8), 1.0))
    assert torch.equal(anonymous, torch.full((8, 8), 2.0))
    assert torch.equal(second, torch.full((8, 8), 6.0))


class _SplitQKVBlock(torch.nn.Module):
    """q/k/v as views of one fused tensor, as the single-file FLUX loader assigns them."""

    def __init__(self, fused: torch.Tensor) -> None:
        super().__init__()
        size = fused.shape[0] // 3
        self.to_q = torch.nn.Parameter(fused[:size], requires_grad=False)
        self.to_k = torch.nn.Parameter(fused[size : 2 * size], requires_grad=False)
        self.to_v = torch.nn.Parameter(fused[2 * size :], requires_grad=False)


def test_views_of_one_mapped_tensor_are_counted_once(monkeypatch):
    """A fused checkpoint tensor split into per-projection views is charged once,
    not once per view; overcounting made a host that fits the copies keep fewer pins."""
    _patch_fake_device(monkeypatch)
    num_layers = 4
    fused = [torch.zeros(24, 8) for _ in range(num_layers)]
    layer_bytes = fused[0].numel() * fused[0].element_size()
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList(_SplitQKVBlock(tensor) for tensor in fused)
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=num_layers,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=host_memory_budget.HostPinBudget(
            available_bytes=2 * layer_bytes, reserve_bytes=0
        ),
        initialize=False,
    )
    mapped_storages = {tensor.untyped_storage().data_ptr() for tensor in fused}
    manager._mapped_regions = SimpleNamespace(
        holds=lambda tensor: tensor.untyped_storage().data_ptr() in mapped_storages
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_are_redundant", lambda: False
    )
    # the host has room to copy every layer once, and no more
    monkeypatch.setattr(
        layerwise_offload_mod,
        "host_copies_would_not_fit",
        lambda weight_bytes: weight_bytes > num_layers * layer_bytes,
    )
    layer_groups = {
        layer_idx: {
            torch.float32: [
                (f"blocks.{layer_idx}.{name}", param)
                for name, param in block.named_parameters()
            ]
        }
        for layer_idx, block in enumerate(model.blocks)
    }

    totals, mapped = manager._layer_byte_totals(layer_groups)
    assert totals == mapped == {idx: layer_bytes for idx in range(num_layers)}

    hosting, pinned_bytes = manager._plan_layer_hosting(layer_groups)
    assert hosting == {0: "pinned", 1: "pinned", 2: "pageable", 3: "pageable"}
    assert pinned_bytes == 2 * layer_bytes


def test_a_mapped_weight_is_not_written_back(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(
        tmp_path, monkeypatch, available_gib=0.001, pin_budget_bytes=0
    )
    before = manager._mapped_cpu_weights[0]["blocks.0.weight"].clone()
    manager._gpu_layers.add(0)
    manager.sync_layer_to_cpu(0)
    after = manager._mapped_cpu_weights[0]["blocks.0.weight"]
    assert torch.equal(before, after), "writeback must not touch the checkpoint"


def test_the_mapped_store_survives_the_placeholder(tmp_path, monkeypatch):
    """The store must not hold the parameter it is about to have overwritten.

    `_to_local_tensor` returns the parameter itself for anything that is not a
    DTensor, so storing it directly stores the parameter. `Tensor.data = ...`
    then swaps that object's storage in place rather than rebinding a name, so
    the store is left holding the `(1,)` placeholder. Nothing raises: the reload
    does `gpu_tensor.copy_(cpu_tensor)`, and a one-element source broadcasts
    into the full shape, so the layer is silently reconstructed from one value.
    """
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    stored = manager._mapped_cpu_weights[0]
    assert stored, "expected the weight to stay mapped"

    parameters = dict(manager.model.named_parameters())
    for name, tensor in stored.items():
        assert tensor.numel() > 1, (
            f"{name} holds {tensor.numel()} element(s): the store is holding the "
            "placeholder that was assigned to the parameter, not the weight"
        )
        assert tensor is not parameters[name], (
            f"{name} in the store is the parameter object itself, so assigning "
            "to the parameter's .data will overwrite the store"
        )
    assert manager._mapped_bytes == sum(
        t.numel() * t.element_size() for t in stored.values()
    ), "the byte counter and the store must describe the same weights"


def test_only_the_layers_the_budget_covers_are_pinned(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    # The pin budget covers two of the four layers. Available host memory sits
    # above the copy reserve by less than all four layers but more than the
    # two pins, so the rest is demoted to the mapping and the pins stand.
    budget = 2 * 1024**3 + 2 * _BLOCK_BYTES
    manager = _mapped_manager(
        tmp_path,
        monkeypatch,
        available_bytes=4 * 1024**3 + 3 * _BLOCK_BYTES,
        pin_budget_bytes=budget,
        num_blocks=4,
    )
    pinned = {i for i in range(4) if manager._consolidated_cpu_weights.get(i)}
    mapped = {i for i in range(4) if manager._mapped_cpu_weights.get(i)}
    assert pinned == {0, 1}, "the layers the budget covers, taken in index order"
    assert mapped == {2, 3}
    assert not (pinned & mapped), "a layer is in one store or the other"


def test_pins_are_given_back_when_they_do_not_fit_the_host(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    # Four fully mapped layers. The budget covers two pins, but each pin copies
    # its whole layer off the mapping and the host only has room for one plus
    # the reserve: the plan must give the second pin back rather than allocate
    # more than the machine has.
    available = 4 * 1024**3 + int(1.5 * _BLOCK_BYTES)
    manager = _mapped_manager(
        tmp_path,
        monkeypatch,
        available_bytes=available,
        pin_budget_bytes=2 * 1024**3 + 2 * _BLOCK_BYTES,
        num_blocks=4,
    )
    on_mapping = {i for i in range(4) if manager._mapped_cpu_weights.get(i)}
    assert on_mapping == {1, 2, 3}, (
        "two pins add two layers of anonymous memory against room for 1.5, so "
        "the least valuable pin (layer 1) is given back"
    )
    pinned = {i for i in range(4) if manager._consolidated_cpu_weights.get(i)}
    assert pinned == {0}


def test_replacing_an_anonymous_original_is_not_charged_as_new(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    # Half of each layer is a fused anonymous tensor whose store buffer
    # replaces it -- a wash. Only the mapped half is a net addition, so a
    # host with room for the mapped halves alone must still pin every layer.
    block = _MIXED_BLOCK_BYTES
    available = 4 * 1024**3 + int(2.5 * block)
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    monkeypatch.setattr(
        host_memory_budget, "host_memory_available_bytes", lambda: available
    )
    model = _MixedModel(tmp_path / "weights.bin", num_blocks=4)
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=4,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=host_memory_budget.HostPinBudget(
            available_bytes=2 * 1024**3 + 3 * block
        ),
        prefetch_size=1,
    )
    on_mapping = {i for i in range(4) if manager._mapped_cpu_weights.get(i)}
    assert not on_mapping, (
        "the net addition is three pinned mapped-halves plus one pageable "
        "mapped-half (2 blocks) against room for 2.5 -- charging the replaced "
        "anonymous originals as new would demote, then strip every pin"
    )
    assert all(manager._consolidated_cpu_weights.get(i) for i in range(4))


def test_every_layer_is_pinned_when_the_budget_covers_them(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(
        tmp_path,
        monkeypatch,
        available_gib=64,
        pin_budget_bytes=64 * 1024**3,
        num_blocks=4,
    )
    assert not any(manager._mapped_cpu_weights.get(i) for i in range(4))
    assert all(manager._consolidated_cpu_weights.get(i) for i in range(4))


def test_no_layer_is_pinned_when_the_budget_is_spent(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(
        tmp_path, monkeypatch, available_bytes=0, pin_budget_bytes=0, num_blocks=4
    )
    assert all(manager._mapped_cpu_weights.get(i) for i in range(4))


def test_an_unpinnable_layer_is_still_copied_when_the_copies_fit(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    # no pinned budget at all, but plenty of host memory: a pageable copy is
    # guaranteed resident where a mapping can be dropped and re-read
    manager = _mapped_manager(
        tmp_path,
        monkeypatch,
        available_gib=64,
        pin_budget_bytes=0,
        num_blocks=4,
    )
    assert not any(manager._mapped_cpu_weights.get(i) for i in range(4))
    assert all(manager._consolidated_cpu_weights.get(i) for i in range(4))


def test_mapped_weights_are_visible_to_checksums(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(
        tmp_path, monkeypatch, available_gib=0.001, pin_budget_bytes=0
    )
    names = {name for name, _ in manager.iter_cpu_weights()}
    assert "blocks.0.weight" in names


def test_a_non_contiguous_mapped_weight_keeps_its_layout(tmp_path, monkeypatch):
    """Staying mapped costs the layout, so a strided weight must not stay.

    The reload path allocates with `torch.empty(shape)` and copies, which is
    layout-agnostic: values survive, strides do not. ModelOpt FP8 calls its
    transposed layout a correctness requirement, so such a weight has to take
    the strided path even when its storage is a mapping the copies cannot
    afford.
    """
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    manager = _mapped_manager(
        tmp_path,
        monkeypatch,
        available_gib=0.001,
        pin_budget_bytes=0,
        block_cls=_TransposedFileBackedBlock,
    )
    name = "blocks.0.weight"
    assert name not in manager._mapped_cpu_weights[0], (
        "a non-contiguous weight stayed mapped, so its layout is dropped "
        "on reload without any error"
    )
    stored = manager._strided_cpu_weights[0][name]
    assert not stored.is_contiguous()
    assert stored.stride() == (1, 8)
    assert manager._weight_metadata[0][name]["preserve_strides"] is True


def test_refitting_a_mapped_weight_updates_the_store(tmp_path, monkeypatch):
    """A refit must reach a mapped weight without writing to the checkpoint,
    and anonymous CPU or owned host replacements must leave mapped_layer_bytes."""
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    path = tmp_path / "weights.bin.0"
    manager = _mapped_manager(
        tmp_path, monkeypatch, available_gib=0.001, pin_budget_bytes=0, num_blocks=2
    )
    name0 = "blocks.0.weight"
    name1 = "blocks.1.weight"
    assert manager._weight_metadata[0][name0]["mapped"] is True
    assert manager.mapped_layer_bytes() == {0: _BLOCK_BYTES, 1: _BLOCK_BYTES}
    on_disk_before = path.read_bytes()

    new_weight = torch.full((8, 8), 3.0)
    updated = manager.update_cpu_weights({name0: new_weight})

    assert updated == {name0}
    assert torch.equal(manager._mapped_cpu_weights[0][name0], new_weight)
    assert path.read_bytes() == on_disk_before, "the checkpoint was written to"
    assert manager.mapped_layer_bytes() == {1: _BLOCK_BYTES}

    # Replacing a mapped weight via a device tensor allocates a manager-owned
    # host buffer; it must not remain counted as a file-backed mapping either.
    owned_src = torch.full((8, 8), 4.0)
    if torch.cuda.is_available():
        gpu_update = owned_src.to("cuda")
    else:

        class _FakeDeviceTensor:
            def __init__(self, data: torch.Tensor) -> None:
                self._data = data
                self.shape = data.shape
                self.dtype = data.dtype
                self.device = SimpleNamespace(type="cuda")

            def detach(self):
                return self

            def is_contiguous(self) -> bool:
                return True

        gpu_update = _FakeDeviceTensor(owned_src)
        monkeypatch.setattr(
            manager, "_issue_host_copy", lambda dst, src: dst.copy_(src._data)
        )
    assert manager.update_cpu_weights({name1: gpu_update}) == {name1}
    assert manager.cpu_weight_is_writable(name1)
    assert torch.equal(manager._mapped_cpu_weights[1][name1], owned_src)
    assert manager.mapped_layer_bytes() == {}


def test_layerwise_tuning_defaults_match_the_group():
    """No per-component entry: the DiT group keeps its knobs, auxiliaries do not."""
    args = _server_args(
        dit_offload_prefetch_size=3,
        dit_layerwise_resident_layers=20,
        dit_layerwise_residency_policy=RESIDENCY_POLICY_STRIDED,
    )
    assert args.layerwise_tuning_for("transformer", dit_group=True) == (
        3.0,
        20.0,
        RESIDENCY_POLICY_STRIDED,
        RESIDENCY_LIFETIME_STAGE,
    )
    assert args.layerwise_tuning_for("text_encoder", dit_group=False) == (
        0.0,
        0.0,
        RESIDENCY_POLICY_LEADING,
        RESIDENCY_LIFETIME_STAGE,
    )


def test_layerwise_tuning_per_component_entry_wins():
    """An auxiliary component can be tuned; its layers cost the same per pass."""
    args = _server_args(
        dit_offload_prefetch_size=3,
        dit_layerwise_resident_layers=20,
        layerwise_prefetch_size="text_encoder=2",
        layerwise_resident_layers="text_encoder=4",
        layerwise_residency_policy={"text_encoder": RESIDENCY_POLICY_STRIDED},
    )
    assert args.layerwise_tuning_for("text_encoder", dit_group=False) == (
        2.0,
        4.0,
        RESIDENCY_POLICY_STRIDED,
        RESIDENCY_LIFETIME_STAGE,
    )
    # an entry for one component leaves every other component alone
    assert args.layerwise_tuning_for("vae", dit_group=False) == (
        0.0,
        0.0,
        RESIDENCY_POLICY_LEADING,
        RESIDENCY_LIFETIME_STAGE,
    )
    assert args.layerwise_tuning_for("transformer", dit_group=True)[:2] == (3.0, 20.0)


def test_layerwise_tuning_rejects_unknown_policy():
    args = _server_args(layerwise_residency_policy="vae=sideways")
    with pytest.raises(ValueError, match="unknown residency policy"):
        args.layerwise_tuning_for("vae", dit_group=False)


def test_layerwise_tuning_accepts_json_and_pair_forms():
    pair = _server_args(layerwise_resident_layers="vae=6,text_encoder=2")
    assert pair.layerwise_tuning_for("vae", dit_group=False)[1] == 6.0
    assert pair.layerwise_tuning_for("text_encoder", dit_group=False)[1] == 2.0
    as_json = _server_args(layerwise_resident_layers='{"vae": 6}')
    assert as_json.layerwise_tuning_for("vae", dit_group=False)[1] == 6.0


def test_non_layer_parking_follows_memory_performance_mode(monkeypatch):
    """The extra transfer per request only pays for itself under memory mode."""
    _patch_fake_device(monkeypatch)
    tight = _ResidentComponent(4)
    tight.configure_layerwise_offload(_server_args(performance_mode="memory"))
    assert tight.park_non_layer_weights_between_uses

    relaxed = _ResidentComponent(4)
    relaxed.configure_layerwise_offload(_server_args(performance_mode="speed"))
    assert not relaxed.park_non_layer_weights_between_uses


def test_parking_leaves_streamed_layer_weights_alone(monkeypatch):
    """Only the parameters no manager streams are moved to the host."""
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="memory"))
    _headroom(monkeypatch, 0)
    managed = comp._managed_layer_parameter_names()
    assert managed, "the managers should own the block parameters"

    comp.park_non_layer_weights()
    parked = comp._parked_non_layer_weights
    assert not (set(parked) & managed), "a streamed layer weight was parked"
    for name, host_tensor in parked.items():
        assert host_tensor.device.type == "cpu", name

    comp.restore_non_layer_weights()
    restored = dict(comp.named_parameters())
    for name, host_tensor in parked.items():
        assert restored[name].shape == host_tensor.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_permanent_parameters_stay_on_device_when_parking(monkeypatch):
    comp = _ParkableResidentComponent(4).cuda()
    comp.configure_layerwise_offload(
        _server_args(
            performance_mode="memory",
            dit_layerwise_resident_layers=2,
            dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
        )
    )
    _headroom(monkeypatch, 0)
    permanent = comp.blocks[0].weight
    pointer = permanent.data_ptr()

    for _ in range(2):
        comp.park_non_layer_weights()
        assert set(comp._parked_non_layer_weights) == {"non_layer"}
        assert permanent.data_ptr() == pointer
        assert comp.non_layer.shape == (1,)
        comp.restore_non_layer_weights()
        assert comp.non_layer.shape == (2,)


def test_non_layer_parking_excludes_permanent_layers(monkeypatch):
    _patch_fake_device(monkeypatch)
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(
        _server_args(
            performance_mode="memory",
            dit_layerwise_resident_layers=2,
            dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
        )
    )
    _headroom(monkeypatch, 0)
    managed = comp._managed_layer_parameter_names()
    assert {"blocks.0.weight", "blocks.1.weight"} <= managed
    assert "non_layer" not in managed

    comp.park_non_layer_weights()
    assert not (managed & comp._parked_non_layer_weights.keys())


def test_parking_is_a_no_op_outside_memory_mode(monkeypatch):
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="speed"))
    comp.park_non_layer_weights()
    assert not comp._parked_non_layer_weights


def _headroom(monkeypatch, gib):
    monkeypatch.setattr(
        layerwise_offload_mod.current_platform,
        "get_available_gpu_memory",
        lambda **_: float(gib),
    )
    module = layerwise_offload_mod.torch.get_device_module()
    monkeypatch.setattr(module, "memory_reserved", lambda *_: 0, raising=False)
    monkeypatch.setattr(module, "memory_allocated", lambda *_: 0, raising=False)


def test_parking_is_skipped_when_the_card_has_room(monkeypatch):
    """A component holding a sliver of a large headroom is left alone."""
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="memory"))
    _headroom(monkeypatch, 400)
    comp.park_non_layer_weights()
    assert not comp._parked_non_layer_weights


def test_parking_happens_when_the_headroom_is_small(monkeypatch):
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="memory"))
    _headroom(monkeypatch, 0)
    comp.park_non_layer_weights()
    assert comp._parked_non_layer_weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "pin_fails", [False, True], ids=["pinned_async", "pin_fallback_sync"]
)
def test_non_layer_parking_pin_and_restore_mode(monkeypatch, pin_fails):
    """Opt-in pinned parking pins copies for async restore and falls back to sync."""
    comp = _ParkableResidentComponent(4).cuda()
    comp.configure_layerwise_offload(
        _server_args(performance_mode="memory", pin_cpu_memory=True)
    )
    comp.pin_parked_non_layer_weights = True
    _headroom(monkeypatch, 0)
    with torch.no_grad():
        comp.non_layer.copy_(torch.tensor([1.5, -2.25], device=comp.non_layer.device))
    original = comp.non_layer.detach().clone()

    pin_attempts = 0
    if pin_fails:

        def fail_pin_memory(_tensor, *args, **kwargs):
            nonlocal pin_attempts
            pin_attempts += 1
            raise RuntimeError("pinning unavailable")

        monkeypatch.setattr(torch.Tensor, "pin_memory", fail_pin_memory)

    comp.park_non_layer_weights()
    host_tensor = comp._parked_non_layer_weights["non_layer"]
    assert host_tensor.device.type == "cpu"
    assert host_tensor.is_pinned() is (not pin_fails)
    if pin_fails:
        assert pin_attempts == 1

    non_blocking_calls = []
    original_to = torch.Tensor.to

    def record_transfer(tensor, *args, **kwargs):
        if tensor is host_tensor:
            non_blocking_calls.append(bool(kwargs.get("non_blocking", False)))
        return original_to(tensor, *args, **kwargs)

    syncs = 0
    orig_current_stream = torch.cuda.current_stream

    class _StreamProxy:
        def __init__(self, stream):
            self._stream = stream

        def synchronize(self):
            nonlocal syncs
            syncs += 1
            return self._stream.synchronize()

        def __getattr__(self, name):
            return getattr(self._stream, name)

    monkeypatch.setattr(torch.Tensor, "to", record_transfer)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: _StreamProxy(orig_current_stream(device)),
    )

    comp.restore_non_layer_weights()
    assert non_blocking_calls == [not pin_fails]
    assert syncs == (0 if pin_fails else 1)
    assert comp.non_layer.device == original.device
    assert torch.equal(comp.non_layer, original)


def test_host_copies_are_given_back_when_room_appears(monkeypatch):
    """Skipping must not leave host memory held for a park that will not happen."""
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="memory"))
    _headroom(monkeypatch, 0)
    comp.park_non_layer_weights()
    assert comp._parked_non_layer_weights
    comp.restore_non_layer_weights()

    _headroom(monkeypatch, 400)
    comp.park_non_layer_weights()
    assert not comp._parked_non_layer_weights, "host copies should be released"


def test_releasing_host_copies_restores_placeholders(monkeypatch):
    """When room appears, release host copies but restore parameters from placeholders."""
    local_device = layerwise_offload_mod.current_platform.get_local_torch_device()
    if local_device.type == "cpu":
        pytest.skip("parking targets device-resident parameters")

    # The parking path is for the non-MPS accelerator path, so bypass the
    # MPS-specific early return while still using the real local device.
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "is_mps", lambda: False)
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="memory"))
    assert comp.non_layer.device.type == local_device.type
    _headroom(monkeypatch, 0)
    comp.park_non_layer_weights()
    assert comp._parked_non_layer_weights
    comp.restore_non_layer_weights()

    _headroom(monkeypatch, 400)
    comp.park_non_layer_weights()
    assert not comp._parked_non_layer_weights
    # Only the non-layer parameter must be restored; streamed layer weights are
    # intentionally left as placeholders by the layerwise manager.
    assert comp.non_layer.shape != (1,), (
        "non_layer left as a (1,) placeholder after host copies were released"
    )


def test_park_placeholders_are_shared(monkeypatch):
    """One stand-in per (device, dtype), not one allocation per parked weight."""
    comp = _ParkableResidentComponent(4)
    comp.configure_layerwise_offload(_server_args(performance_mode="memory"))
    _headroom(monkeypatch, 0)
    comp.park_non_layer_weights()
    managed = comp._managed_layer_parameter_names()
    stand_ins = {
        id(p) for n, p in comp.named_parameters() if n not in managed and p.numel() == 1
    }
    assert len(stand_ins) <= len(comp._park_placeholders)


def _layer_weight_ok(layer: torch.nn.Module) -> bool:
    return tuple(layer.weight.shape) != (1,)


def test_skip_middle_layers_loads_destination_weights(monkeypatch):
    """Cache-DiT DBCache shape: run Fn, jump to Bn, middle never forwards.

    The destination layer used to see empty(1,) weights when wraparound
    prefetch and the sequential i+1 window desynced. The jump must sync-load
    Bn and leave the skipped gap released.
    """
    _patch_fake_device(monkeypatch)
    model = _RunnableBlockModel(8)
    manager = _resident_manager(model, num_layers=8, prefetch_size=1)

    hidden = torch.ones(1, 2)
    fn_end = 1
    bn_start = 6
    for layer in model.blocks[:fn_end]:
        hidden = layer(hidden)
    for layer in model.blocks[bn_start:]:
        hidden = layer(hidden)

    assert hidden.shape == (1, 2)
    for idx in range(fn_end, bn_start):
        assert idx not in manager._gpu_layers, idx
        assert not _layer_weight_ok(model.blocks[idx]), idx


def test_skip_only_fn_releases_speculative_prefetch_on_next_step(monkeypatch):
    """Fn-only step (Cache-DiT hit with Bn=0) must not leak the i+1 prefetch."""
    _patch_fake_device(monkeypatch)
    model = _RunnableBlockModel(8)
    manager = _resident_manager(model, num_layers=8, prefetch_size=1)

    hidden = torch.ones(1, 2)
    hidden = model.blocks[0](hidden)
    # Layer 0's leading burst prefetches layer 1; that layer never runs.
    assert 1 in manager._gpu_layers

    # Next denoise step's prepare drops leftovers that never posted.
    manager.prepare_for_next_req(non_blocking=False)
    assert 1 not in manager._gpu_layers


def test_last_layer_wraps_to_next_step_head(monkeypatch):
    """A full-stack step may hide the next step's layer 0 behind the last layer."""
    _patch_fake_device(monkeypatch)
    model = _RunnableBlockModel(8)
    manager = _resident_manager(model, num_layers=8, prefetch_size=1)

    hidden = torch.ones(1, 2)
    for layer in model.blocks:
        hidden = layer(hidden)

    assert hidden.shape == (1, 2)
    assert 0 in manager._gpu_layers
    assert 7 not in manager._gpu_layers


def _dbcache_layers(num_layers: int, fn: int, bn: int) -> list[int]:
    """Layers CachedBlocks would call for one DBCache step."""
    fn = min(max(fn, 0), num_layers)
    bn = min(max(bn, 0), num_layers - fn)
    layers = list(range(fn))
    if bn:
        layers.extend(range(num_layers - bn, num_layers))
    return layers


def _run_layer_set(model, layer_indices: list[int]) -> torch.Tensor:
    hidden = torch.ones(1, 2)
    for idx in layer_indices:
        hidden = model.blocks[idx](hidden)
    return hidden


@pytest.mark.parametrize("num_layers", [8, 12])
@pytest.mark.parametrize(
    "fn,bn",
    [
        (1, 0),  # default Cache-DiT hit
        (1, 1),
        (1, 2),
        (2, 0),
        (2, 2),
        (4, 2),
        (3, 5),  # Fn+Bn == 8, no gap when num_layers=8
        (8, 0),  # full stack / miss
    ],
)
@pytest.mark.parametrize("prefetch_size", [1, 2])
@pytest.mark.parametrize(
    "residency_policy",
    [RESIDENCY_POLICY_LEADING, RESIDENCY_POLICY_STRIDED],
)
def test_dbcache_layer_patterns_never_see_empty_weights(
    monkeypatch, num_layers, fn, bn, prefetch_size, residency_policy
):
    """Hit / miss / hit-again under several Cache-DiT Fn/Bn and prefetch windows."""
    if fn + bn > num_layers:
        pytest.skip("Fn+Bn exceeds this stack")
    _patch_fake_device(monkeypatch)
    model = _RunnableBlockModel(num_layers)
    manager = _resident_manager(
        model,
        num_layers=num_layers,
        prefetch_size=prefetch_size,
        residency_policy=residency_policy,
        resident_layers=0,
    )

    hit_layers = _dbcache_layers(num_layers, fn, bn)
    miss_layers = list(range(num_layers))
    gap = [idx for idx in miss_layers if idx not in set(hit_layers)]

    def _assert_gpu_layers_have_real_weights() -> None:
        for idx in range(num_layers):
            on_gpu = idx in manager._gpu_layers
            assert _layer_weight_ok(model.blocks[idx]) is on_gpu, idx

    hidden = _run_layer_set(model, hit_layers)
    assert hidden.shape == (1, 2)
    _assert_gpu_layers_have_real_weights()

    # Speculative Mn prefetch may still sit on GPU until the next prepare.
    manager.prepare_for_next_req(non_blocking=False)
    keep = set(manager._head_of_stream()) | set(manager._retained_set)
    for idx in gap:
        if idx not in keep:
            assert idx not in manager._gpu_layers, idx
            assert not _layer_weight_ok(model.blocks[idx]), idx

    hidden = _run_layer_set(model, miss_layers)
    assert hidden.shape == (1, 2)
    _assert_gpu_layers_have_real_weights()

    manager.prepare_for_next_req(non_blocking=False)
    hidden = _run_layer_set(model, hit_layers)
    assert hidden.shape == (1, 2)
    _assert_gpu_layers_have_real_weights()

    # Two hits in a row (Bn=0 never reaches last layer; still must rematerialize 0).
    manager.prepare_for_next_req(non_blocking=False)
    hidden = _run_layer_set(model, hit_layers)
    assert hidden.shape == (1, 2)
    _assert_gpu_layers_have_real_weights()


@pytest.mark.parametrize(
    "step_kinds",
    [
        # SCM-style: forced compute (full stack) mixed with DBCache hits.
        ("full", "hit10", "hit10", "full", "hit12", "hit10"),
        # TaylorSeer does not change which blocks CachedBlocks calls.
        ("full", "full", "hit20", "hit20", "hit12", "full"),
    ],
)
def test_mixed_scm_and_dbcache_step_schedule(monkeypatch, step_kinds):
    """A request is a sequence of full-stack and skip-compute steps."""
    _patch_fake_device(monkeypatch)
    num_layers = 8
    model = _RunnableBlockModel(num_layers)
    manager = _resident_manager(model, num_layers=num_layers, prefetch_size=2)
    kind_to_layers = {
        "full": list(range(num_layers)),
        "hit10": _dbcache_layers(num_layers, 1, 0),
        "hit12": _dbcache_layers(num_layers, 1, 2),
        "hit20": _dbcache_layers(num_layers, 2, 0),
    }
    for kind in step_kinds:
        hidden = _run_layer_set(model, kind_to_layers[kind])
        assert hidden.shape == (1, 2)
        for idx in range(num_layers):
            on_gpu = idx in manager._gpu_layers
            assert _layer_weight_ok(model.blocks[idx]) is on_gpu, (kind, idx)
        manager.prepare_for_next_req(non_blocking=False)


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")
def test_mapped_layers_read_directly_when_the_host_cannot_cache_them(
    tmp_path, monkeypatch
):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    monkeypatch.setattr(mapped_weights, "MAPPED_DIRECT_READ_MIN_BYTES", 1)
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_are_redundant", lambda: False
    )

    # the page cache cannot hold the mapping: it is re-read from the drive every pass
    monkeypatch.setattr(
        layerwise_offload_mod, "page_cache_cannot_hold", lambda _bytes: True
    )
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    assert manager._mapped_cpu_weights[0], "expected the weight to stay mapped"
    assert manager._ensure_mapped_courier().direct_read

    # the same mapping on a host that can cache it keeps the page-cache path
    monkeypatch.setattr(
        layerwise_offload_mod, "page_cache_cannot_hold", lambda _bytes: False
    )
    manager._mapped_courier = None
    assert not manager._ensure_mapped_courier().direct_read


@pytest.mark.skipif(mapped_weights._libc is None, reason="needs libc mincore")
def test_resident_fraction_sees_the_pages_the_cache_holds(tmp_path):
    path = tmp_path / "cached.bin"
    path.write_bytes(b"\x01" * (16 << 20))
    mapped = torch.from_file(str(path), shared=True, size=16 << 20, dtype=torch.uint8)
    mapped.sum()  # touch every page
    fraction = mapped_weights._resident_fraction(mapped.data_ptr(), mapped.numel())
    assert fraction >= 0.9


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")
def test_cached_mapped_layers_are_copied_rather_than_re_read(tmp_path, monkeypatch):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    monkeypatch.setattr(mapped_weights, "MAPPED_DIRECT_READ_MIN_BYTES", 1)
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_are_redundant", lambda: False
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_would_not_fit", lambda _bytes: True
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "page_cache_cannot_hold", lambda _bytes: True
    )
    # the page cache holds the layer: shipping it is a memcpy, not a drive read
    monkeypatch.setattr(mapped_weights, "_resident_fraction", lambda *_a, **_k: 1.0)
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    courier = manager._ensure_mapped_courier()
    assert courier.direct_read
    manager.prefetch_layer(0, non_blocking=False)
    assert 0 in manager._gpu_layers
    assert courier.stats["cached_layers"] >= 1
    assert courier.stats["direct_read_bytes"] == 0


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")
def test_blocking_loads_of_cold_mapped_layers_go_through_the_courier(
    tmp_path, monkeypatch
):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    monkeypatch.setattr(mapped_weights, "MAPPED_DIRECT_READ_MIN_BYTES", 1)
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_are_redundant", lambda: False
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_would_not_fit", lambda _bytes: True
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "page_cache_cannot_hold", lambda _bytes: True
    )
    monkeypatch.setattr(mapped_weights, "_resident_fraction", lambda *_a, **_k: 0.0)
    manager = _mapped_manager(tmp_path, monkeypatch, available_gib=0.001)
    courier = manager._ensure_mapped_courier()
    assert courier.direct_read
    # a blocking load (how a resident set is armed) is shipped by the courier too
    manager.prefetch_layer(0, non_blocking=False)
    assert 0 in manager._gpu_layers and not manager._courier_inflight
    assert courier.stats["layers"] == 1
    assert torch.equal(manager.model.blocks[0].weight.detach().cpu(), torch.zeros(8, 8))


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")
def test_a_fully_resident_small_component_may_still_read_directly(
    tmp_path, monkeypatch
):
    if not pathlib.Path("/proc/self/maps").exists():
        pytest.skip("needs /proc to tell a mapping from anonymous memory")
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_are_redundant", lambda: False
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "host_copies_would_not_fit", lambda _bytes: True
    )
    monkeypatch.setattr(
        layerwise_offload_mod, "page_cache_cannot_hold", lambda _bytes: True
    )
    # far below the size floor, but every layer is resident: it is armed once
    # per request, so there is no re-streamed pass for the floor to protect
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
    monkeypatch.setattr(
        host_memory_budget, "host_memory_available_bytes", lambda: 1 << 20
    )
    model = _FileBackedModel(tmp_path / "weights.bin", num_blocks=2)
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=2,
        enabled=True,
        pin_cpu_memory=True,
        prefetch_size=1,
        resident_layers=2,
    )
    assert manager._mapped_cpu_weights[0] and not manager._streamed_order
    assert manager._ensure_mapped_courier().direct_read


@pytest.mark.skipif(mapped_weights._libc is None, reason="needs libc mincore")
def test_resident_fraction_samples_a_large_mapping_at_page_aligned_offsets(tmp_path):
    # large enough that the sampling stride exceeds one window: every window
    # must start on a page boundary or mincore rejects it and the answer is -1
    path = tmp_path / "large.bin"
    path.write_bytes(b"\x01" * (96 << 20))
    mapped = torch.from_file(str(path), shared=True, size=96 << 20, dtype=torch.uint8)
    mapped.sum()
    fraction = mapped_weights._resident_fraction(
        mapped.data_ptr() + 1000, (96 << 20) - 1000
    )
    assert fraction >= 0.9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_large_pinned_stores_are_registered_in_place_at_exact_size(monkeypatch):
    pooled = []
    empty = torch.empty

    def record_pool_use(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pooled.append(kwargs)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", record_pool_use)
    nbytes = mapped_weights._REGISTER_MIN_BYTES + 4096
    tensor = mapped_weights._pinned_empty(nbytes, dtype=torch.uint8)
    # locked where it was allocated: pinned, no pool block, no rounding
    assert tensor.is_pinned()
    assert tensor.untyped_storage().nbytes() == nbytes
    assert pooled == []
    del tensor
    gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_small_pinned_stores_keep_using_the_pool(monkeypatch):
    pooled = []
    empty = torch.empty

    def record_pool_use(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pooled.append(kwargs)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", record_pool_use)
    tensor = mapped_weights._pinned_empty(1024, dtype=torch.float32)
    assert tensor.is_pinned()
    assert len(pooled) == 1


# --- permanent residency lifetime -------------------------------------------


def _permanent_manager(model, *, num_layers, resident_layers, prefetch_size=1):
    return _resident_manager(
        model,
        num_layers=num_layers,
        prefetch_size=prefetch_size,
        resident_layers=resident_layers,
        residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
    )


def test_permanent_residents_are_placed_at_load_without_a_host_store(monkeypatch):
    """`permanent` puts the resident set on the device in the constructor.

    Not on the first forward, not during warmup: at load. And it keeps no host
    copy of those layers -- there is nothing to reload them from because
    nothing ever releases them.
    """
    _patch_fake_device(monkeypatch)
    model = _MultiBlockModel(6)
    originals = [model.blocks[i].weight.detach().clone() for i in range(6)]
    manager = _permanent_manager(model, num_layers=6, resident_layers=3)

    assert manager._permanent_set == frozenset({0, 1, 2})
    # Armed from load: the forward-lifetime set waits for the first forward.
    assert manager._residency_active is True
    assert manager._retained_layers == 3
    assert {0, 1, 2} <= manager._gpu_layers
    for i in range(3):
        assert i not in manager._weight_metadata
        assert not manager._consolidated_cpu_weights.get(i)
        assert torch.equal(model.blocks[i].weight, originals[i])
        # a strided view keeps its layout, as the strided host store would have
        assert model.blocks[i].weight.stride() == originals[i].stride()
    # Streamed layers take the ordinary path: a host store, and a placeholder
    # until prefetched. The head of the stream is now layer 3, not layer 0.
    assert 3 in manager._gpu_layers
    for i in (4, 5):
        assert i in manager._weight_metadata
        assert tuple(model.blocks[i].weight.shape) == (1,)


def test_permanent_residents_are_not_marked_layerwise_offloaded(monkeypatch):
    """Only host-backed layers opt out of weight caches and stay in manager targets.

    Permanent resident layers are never swapped or released, so they should keep
    weight caches (such as FP8 dequant promotion) and let replaced parameters be
    freed. Stage-lifetime resident layers still swap between requests and must
    remain marked.
    """
    _patch_fake_device(monkeypatch)
    perm_model = _MultiBlockModel(4)
    perm_manager = _permanent_manager(perm_model, num_layers=4, resident_layers=2)
    for i in (0, 1):
        assert not getattr(
            perm_model.blocks[i].weight, "_sglang_layerwise_offloaded", False
        )
        assert f"blocks.{i}.weight" not in perm_manager._named_parameters
    for i in (2, 3):
        assert getattr(
            perm_model.blocks[i].weight, "_sglang_layerwise_offloaded", False
        )
        assert f"blocks.{i}.weight" in perm_manager._named_parameters

    # Replacing a permanent resident parameter (as FP8 promotion does) must not
    # be kept alive by the offload manager.
    old_ref = weakref.ref(perm_model.blocks[0].weight)
    perm_model.blocks[0].weight = torch.nn.Parameter(
        perm_model.blocks[0].weight.detach().clone(), requires_grad=False
    )
    gc.collect()
    assert old_ref() is None

    # Stage-lifetime resident layers have host stores and still swap on release.
    stage_model = _MultiBlockModel(4)
    stage_manager = _resident_manager(stage_model, num_layers=4, resident_layers=2)
    for i in range(4):
        assert getattr(
            stage_model.blocks[i].weight, "_sglang_layerwise_offloaded", False
        )
        assert f"blocks.{i}.weight" in stage_manager._named_parameters


def test_permanent_residents_survive_every_release_path(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _permanent_manager(_MultiBlockModel(6), num_layers=6, resident_layers=3)
    manager.prefetch_layer(4, non_blocking=False)
    assert {0, 1, 2, 3, 4} <= manager._gpu_layers

    manager.release_layer(0, force=True)
    assert 0 in manager._gpu_layers
    manager.release_all()
    assert manager._gpu_layers == {0, 1, 2}
    # Nothing to write back and nothing to write it to; must be a no-op.
    manager.sync_all_layers_to_cpu()
    assert manager._gpu_layers == {0, 1, 2}


def test_prepare_does_not_touch_permanent_residents(monkeypatch):
    _patch_fake_device(monkeypatch)
    model = _MultiBlockModel(6)
    manager = _permanent_manager(model, num_layers=6, resident_layers=3)
    manager.release_all()
    before = [model.blocks[i].weight.data_ptr() for i in range(3)]

    log = _record_prepare(manager, monkeypatch)
    manager.prepare_for_next_req(non_blocking=False)

    prefetched = [entry[1] for entry in log if entry[0] == "prefetch"]
    assert not set(prefetched) & {0, 1, 2}
    assert 3 in prefetched
    assert [model.blocks[i].weight.data_ptr() for i in range(3)] == before


def test_permanent_residents_survive_disable_and_enable_offload(monkeypatch):
    """The compile-warmup and LoRA paths toggle offload off and on again.

    Off loads every layer; on syncs the loaded layers back to their host
    stores and releases them. Permanent layers have no host store and must
    come out of that round trip untouched, with the streamed layer released
    as before.
    """
    _patch_fake_device(monkeypatch)
    model = _MixinModel()
    model.configure_layerwise_offload(
        _server_args(
            dit_layerwise_offload=True,
            dit_layerwise_resident_layers=2,
            dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
        )
    )
    (manager,) = model.layerwise_offload_managers
    assert manager._permanent_set == frozenset({0, 1})
    expected = torch.arange(9, dtype=torch.float32).reshape(3, 3)

    model.disable_offload()
    assert not is_layerwise_offloaded_module(model)
    model.enable_offload()
    assert is_layerwise_offloaded_module(model)

    assert {0, 1} <= manager._gpu_layers
    for i in (0, 1):
        assert torch.equal(model.blocks[i].weight, expected)
    assert tuple(model.blocks[2].weight.shape) == (1,)


def test_iter_materialized_weights_reads_permanent_residents_from_the_module(
    monkeypatch,
):
    _patch_fake_device(monkeypatch)
    model = _MixinModel()
    model.configure_layerwise_offload(
        _server_args(
            dit_layerwise_offload=True,
            dit_layerwise_resident_layers=2,
            dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
        )
    )
    expected = torch.arange(9, dtype=torch.float32).reshape(3, 3)

    materialized = dict(iter_materialized_weights(model))
    assert sorted(materialized) == sorted(name for name, _ in model.named_parameters())
    # permanent: the module's own tensor; streamed: rebuilt from the host store
    assert torch.equal(materialized["blocks.0.weight"], expected)
    assert torch.equal(materialized["blocks.2.weight"], expected)


def test_permanent_residents_stay_out_of_the_host_pin_plan(monkeypatch):
    _patch_fake_device(monkeypatch)
    planned = {}
    original = LayerwiseOffloadManager._plan_layer_hosting

    def spy(self, layer_groups):
        planned["layers"] = sorted(layer_groups)
        return original(self, layer_groups)

    monkeypatch.setattr(LayerwiseOffloadManager, "_plan_layer_hosting", spy)
    _permanent_manager(_MultiBlockModel(6), num_layers=6, resident_layers=3)
    assert planned["layers"] == [3, 4, 5]


def test_permanent_lifetime_with_no_resident_layers_warns_and_streams(monkeypatch):
    _patch_fake_device(monkeypatch)
    warnings = []
    monkeypatch.setattr(
        layerwise_offload_mod.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    manager = _permanent_manager(_MultiBlockModel(4), num_layers=4, resident_layers=0)
    assert manager._permanent_set == frozenset()
    assert manager._residency_active is False
    assert any("permanent residency with no resident layers" in w for w in warnings)


def test_unknown_residency_lifetime_is_rejected(monkeypatch):
    _patch_fake_device(monkeypatch)
    with pytest.raises(ValueError, match="unknown residency lifetime"):
        _resident_manager(
            _MultiBlockModel(4),
            num_layers=4,
            resident_layers=2,
            residency_lifetime="sometimes",
        )


def test_stage_lifetime_is_the_default_and_unchanged(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(4), num_layers=4, prefetch_size=1, resident_layers=2
    )
    assert manager.residency_lifetime == RESIDENCY_LIFETIME_STAGE
    assert manager._permanent_set == frozenset()
    assert manager._residency_active is False
    for i in range(4):
        assert i in manager._weight_metadata


def test_layerwise_tuning_returns_the_lifetime():
    args = _server_args(
        dit_layerwise_resident_layers=20,
        dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
        layerwise_residency_lifetime="video_vae=stage",
    )
    assert (
        args.layerwise_tuning_for("transformer", dit_group=True)[3]
        == RESIDENCY_LIFETIME_PERMANENT
    )
    assert (
        args.layerwise_tuning_for("video_vae", dit_group=False)[3]
        == RESIDENCY_LIFETIME_STAGE
    )
    # the DiT-group default is not the auxiliary default
    assert (
        args.layerwise_tuning_for("text_encoder", dit_group=False)[3]
        == RESIDENCY_LIFETIME_STAGE
    )


def test_forward_is_accepted_as_the_old_name_of_stage(monkeypatch):
    _patch_fake_device(monkeypatch)
    manager = _resident_manager(
        _MultiBlockModel(4),
        num_layers=4,
        resident_layers=2,
        residency_lifetime="forward",
    )
    assert manager.residency_lifetime == RESIDENCY_LIFETIME_STAGE
    args = _server_args(layerwise_residency_lifetime="video_vae=forward")
    assert (
        args.layerwise_tuning_for("video_vae", dit_group=False)[3]
        == RESIDENCY_LIFETIME_STAGE
    )


def test_layerwise_tuning_rejects_unknown_lifetime():
    args = _server_args(layerwise_residency_lifetime="vae=sometimes")
    with pytest.raises(ValueError, match="unknown residency lifetime"):
        args.layerwise_tuning_for("vae", dit_group=False)


def test_configure_logs_a_permanent_lifetime(monkeypatch):
    _patch_fake_device(monkeypatch)
    logs = []
    for logger in (mixin.logger, layerwise_offload_mod.logger):
        monkeypatch.setattr(
            logger, "info", lambda message, *args: logs.append(message % args)
        )
    comp = _ResidentComponent(8)
    comp.configure_layerwise_offload(
        _server_args(
            dit_offload_prefetch_size=2,
            dit_layerwise_resident_layers=3,
            dit_layerwise_residency_lifetime=RESIDENCY_LIFETIME_PERMANENT,
        ),
        component_name="transformer",
    )
    assert any("placed 3 permanent resident layers" in line for line in logs)
    assert logs[-1].endswith("resident=3/8 (permanent), policy=leading")


class _LoRAWrap(torch.nn.Module):
    """Mimic BaseLayerWithLoRA: live Parameter name becomes *.base_layer.weight."""

    def __init__(self, base: torch.nn.Module) -> None:
        super().__init__()
        self.base_layer = base

    @property
    def weight(self):
        return self.base_layer.weight


def test_offload_param_name_aliases_cover_lora_wrap():
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
        offload_param_name_aliases,
    )

    aliases = offload_param_name_aliases("blocks.0.weight")
    assert "blocks.0.weight" in aliases
    assert "blocks.0.base_layer.weight" in aliases
    assert "blocks.0.weight" in offload_param_name_aliases("blocks.0.base_layer.weight")


def test_parking_does_not_steal_lora_wrapped_layer_weights(monkeypatch):
    """After wrap, live names are *.base_layer.weight; park must still skip them."""
    _patch_fake_device(monkeypatch)
    model = _MixinModel()
    model.configure_layerwise_offload(_server_args(performance_mode="memory"))
    _headroom(monkeypatch, 0)

    for i, block in enumerate(list(model.blocks)):
        model.blocks[i] = _LoRAWrap(block)

    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
        refresh_layerwise_targets,
    )

    refresh_layerwise_targets(model)
    live_names = {n for n, _ in model.named_parameters() if n.endswith(".weight")}
    assert any("base_layer.weight" in n for n in live_names)

    managed = model._managed_layer_parameter_names()
    assert live_names <= managed

    model.park_non_layer_weights()
    parked = set(model._parked_non_layer_weights)
    assert not (parked & live_names), parked


def test_iter_materialized_weights_skips_wrapped_placeholders(monkeypatch):
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
        iter_materialized_weights,
        refresh_layerwise_targets,
    )

    model = _configure_mixin_model(monkeypatch)
    before = dict(iter_materialized_weights(model))
    assert "blocks.0.weight" in before
    assert before["blocks.0.weight"].numel() > 1

    for i, block in enumerate(list(model.blocks)):
        model.blocks[i] = _LoRAWrap(block)
    refresh_layerwise_targets(model)

    after = dict(iter_materialized_weights(model))
    assert "blocks.0.weight" in after
    assert after["blocks.0.weight"].numel() > 1
    assert "blocks.0.base_layer.weight" not in after


def test_write_dense_weight_keeps_manager_parameter(monkeypatch):
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
        write_dense_weight,
    )

    model = _configure_mixin_model(monkeypatch)
    layer = model.blocks[0]
    manager = model.layerwise_offload_managers[0]
    original = manager.get_target_with_name("blocks.0.weight")
    layer._offload_root = model
    layer._offload_param_prefix = "blocks.0"

    merged = torch.arange(9, dtype=torch.float32).reshape(3, 3) + 7
    with torch.no_grad():
        write_dense_weight(layer, merged)

    assert manager.get_target_with_name("blocks.0.weight") is original
    got = manager.get_cpu_weight("blocks.0.weight")
    assert got is not None
    torch.testing.assert_close(got, merged)


def test_finish_offload_writeback_is_noop_when_idle():
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
        finish_offload_writeback,
    )

    finish_offload_writeback()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
@pytest.mark.parametrize("side_stream", [False, True])
@torch.no_grad()
def test_layerwise_breakable_graph_preserves_copies_and_event_lifetimes(side_stream):
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
        BaseBreakableCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        eager_on_graph,
    )

    @eager_on_graph(output_factory=torch.empty_like, pass_output=True)
    def boundary(x, out=None):
        if out is None:
            return x
        out.copy_(x)
        return out

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(256, 256) for _ in range(4)]
            )
            self.offset = torch.nn.Parameter(torch.randn(256))
            self.compute_stream = torch.cuda.Stream() if side_stream else None

        def forward(self, x):
            for block in self.blocks:
                if self.compute_stream is None:
                    x = block(x).relu()
                else:
                    current_stream = torch.cuda.current_stream()
                    self.compute_stream.wait_stream(current_stream)
                    with torch.cuda.stream(self.compute_stream):
                        x = block(x).relu()
                    current_stream.wait_stream(self.compute_stream)
                x = boundary(x)
            return x + self.offset

    torch.manual_seed(42)
    device = torch.device("cuda")
    model = Model().to(device)
    inputs = [torch.randn(n, 256, device=device) for n in (8, 16)]
    expected = [model(x).clone() for x in inputs]
    manager = LayerwiseOffloadManager(
        model, layers_attr_str="blocks", num_layers=4, enabled=True
    )
    model.layerwise_offload_managers = [manager]
    copy_stream = manager.copy_stream
    runner = BaseBreakableCudaGraphRunner(model, device)
    try:
        for x in inputs:
            assert runner.capture(x=x)
        assert len(runner.entries) == 2
        # Rebinding component weights must not invalidate captured storage.
        model.offset.data = model.offset.data.clone()
        for x, reference in zip(inputs * 2, expected * 2):
            torch.testing.assert_close(runner(x=x), reference, rtol=0, atol=0)
        assert manager.copy_stream is copy_stream
        assert manager._graph_capture_keepalive is None
        assert not manager._gpu_layers
        runner.reset()
        torch.testing.assert_close(model(inputs[0]), expected[0], rtol=0, atol=0)
    finally:
        runner.reset()
        manager.release_all()
        manager.remove_forward_hooks()


class _UsageTrackedModel(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_layerwise_usage_tracker_leaves_layers_hook_free():
    module = _UsageTrackedModel()
    hooks_seen = []

    class Probe(torch.nn.Module):
        def forward(self, x):
            hooks_seen.append(any(layer._forward_pre_hooks for layer in module.blocks))
            return x

    module.blocks.append(Probe())
    global_hooks = torch.nn.modules.module._global_forward_pre_hooks
    hooks_before = len(global_hooks)
    tracker = LayerwiseUsageTracker({"transformer": module, "scheduler": object()})

    module(torch.zeros(1))
    uses = tracker.finish()

    # models take fast paths that need hook-free blocks
    assert hooks_seen == [False]
    assert uses == {"transformer": {"blocks": (1, 1, 1)}}
    assert len(global_hooks) == hooks_before


def test_layerwise_usage_tracker_attributes_calls_to_stages():
    module = _UsageTrackedModel()
    stage = None
    tracker = LayerwiseUsageTracker(
        {"transformer": module}, stage_name_provider=lambda: stage
    )

    module(torch.zeros(1))
    stage = "denoise"
    module(torch.zeros(1))
    module(torch.zeros(1))
    stage = "refine"
    module(torch.zeros(1))
    uses, uses_by_stage = tracker.finish_with_stages()

    assert uses == {"transformer": {"blocks": (4, 4)}}
    assert uses_by_stage == {
        "denoise": {"transformer": {"blocks": (2, 2)}},
        "refine": {"transformer": {"blocks": (1, 1)}},
    }
