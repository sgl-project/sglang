from collections import defaultdict
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from prometheus_client import CollectorRegistry
from safetensors.torch import save_file
from torch.multiprocessing.reductions import StorageWeakRef

import sglang.multimodal_gen.runtime.layers.linear as linear
from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache
from sglang.multimodal_gen.runtime.distributed import group_coordinator, parallel_state
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    wrap_with_lora_layer,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_lora
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics
from sglang.multimodal_gen.runtime.pipelines_core.lora.lora_merge_cache import (
    LoraMergeCache,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.peft_adapter import (
    load_peft_config,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.lora.request_adapters import (
    RequestLoRARegistry,
)
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.multimodal_gen.runtime.post_training.weights_updater import WeightsUpdater
from sglang.srt.layers import amx_utils
from sglang.srt.utils import cpu_has_amx_support

_RANK_PATCH = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline.dist.get_rank"


class _TestLoRAPipeline(LoRAPipeline):
    def create_pipeline_stages(self, server_args):
        return None


def _make_layer() -> BaseLayerWithLoRA:
    return BaseLayerWithLoRA(torch.nn.Linear(2, 2, bias=False))


def _make_pipeline(layer: BaseLayerWithLoRA) -> _TestLoRAPipeline:
    pipeline = object.__new__(_TestLoRAPipeline)
    pipeline._stages = []
    pipeline.modules = {"transformer": torch.nn.Module()}
    pipeline.server_args = SimpleNamespace(
        lora_alpha=None,
        lora_merge_mode="dynamic",
        model_path="/model",
    )
    pipeline.lora_initialized = True
    pipeline.lora_adapters = defaultdict(dict)
    pipeline.loaded_adapter_paths = {"adapter": "/adapter"}
    pipeline.loaded_adapter_files = {}
    pipeline.loaded_adapter_configs = {}
    pipeline.loaded_adapter_fingerprints = {}
    pipeline.loaded_adapter_alphas = {"adapter": None}
    pipeline.cur_adapter_name = {}
    pipeline.cur_adapter_path = {}
    pipeline.cur_adapter_strength = {}
    pipeline.cur_adapter_config = {}
    pipeline.lora_layers = {"linear": layer}
    pipeline.lora_layers_transformer_2 = {}
    pipeline.lora_layers_critic = {}
    pipeline.is_lora_merged = {}
    pipeline.component_residency_manager = None
    pipeline._request_registry = RequestLoRARegistry({}, capacity=8)

    pipeline.lora_adapters["adapter"]["linear.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["adapter"]["linear.lora_B"] = torch.ones(2, 1)
    return pipeline


@pytest.mark.parametrize("layerwise", [True, False])
def test_temporary_offload_transition_reports_to_residency_manager(layerwise):
    pipeline = _make_pipeline(_make_layer())
    module = Mock()
    pipeline.modules = {"transformer": module}
    events = []

    @contextmanager
    def record_transition(names):
        events.append(("enter", list(names)))
        yield
        events.append(("exit", list(names)))

    pipeline.component_residency_manager = SimpleNamespace(
        full_weight_transition=record_transition
    )
    module.disable_offload.side_effect = lambda: events.append(("disable", None))
    module.enable_offload.side_effect = lambda: events.append(("enable", None))

    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline."
        "is_layerwise_offloaded_module",
        return_value=layerwise,
    ):
        with pipeline._temporarily_disable_offload(
            target="transformer", use_module_names_only=True
        ) as disabled:
            assert disabled == ([module] if layerwise else [])

    expected = [("enter", ["transformer"])]
    if layerwise:
        expected += [("disable", None), ("enable", None)]
    expected.append(("exit", ["transformer"]))
    assert events == expected


def test_worker_metrics_count_individual_adapters_in_multi_lora():
    pipeline = _make_pipeline(_make_layer())
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    pipeline.loaded_adapter_paths["second"] = "/second"
    pipeline.loaded_adapter_alphas["second"] = None
    pipeline.lora_adapters["second"] = pipeline.lora_adapters["adapter"]
    registry = CollectorRegistry()
    worker = GPUWorker.__new__(GPUWorker)
    worker.pipeline = pipeline
    worker.server_args = SimpleNamespace()
    worker.metrics = DiffusionMetrics(role="monolithic", replica="0", registry=registry)
    with (
        patch(_RANK_PATCH, return_value=0),
        patch(
            "sglang.multimodal_gen.runtime.managers.gpu_worker"
            ".get_global_component_residency_manager"
        ) as residency_manager,
    ):
        worker.set_lora(
            ["adapter", "second"],
            [None, None],
            target="transformer",
            strength=[0.5, 0.5],
            merge_mode="merge",
        )
    # the merge snapshots device weights against the worker's host pin budget
    residency_manager.assert_called_once_with(pipeline, worker.server_args)
    assert (
        registry.get_sample_value(
            "sglang:diffusion_lora_active_adapters",
            {"role": "monolithic", "replica": "0"},
        )
        == 2
    )
    assert pipeline.get_lora_status()["active"]["transformer"][0]["nicknames"] == [
        "adapter",
        "second",
    ]


@pytest.fixture
def file_lora_pipeline():
    pipeline = _make_pipeline(_make_layer())
    pipeline._temporarily_disable_offload = lambda **kwargs: nullcontext()
    pipeline.device = "cpu"
    pipeline.server_args.lora_path = None
    pipeline.modules["transformer"].param_names_mapping = {}
    pipeline.modules["transformer"].lora_param_names_mapping = {}
    pipeline.server_args.pipeline_config = SimpleNamespace(
        dit_config=SimpleNamespace(
            arch_config=SimpleNamespace(
                param_names_mapping={}, lora_param_names_mapping={}
            )
        )
    )
    return pipeline


@pytest.mark.parametrize(
    "invalid",
    ["unknown_layout", "wrong_target", "missing_B", "offset_only", "missing_target"],
)
def test_invalid_lora_switch_keeps_active_weights_and_cache(
    file_lora_pipeline, tmp_path, invalid
):
    pipeline = file_lora_pipeline
    layer = pipeline.lora_layers["linear"]
    pipeline.lora_layers_transformer_2 = {"other": _make_layer()}
    previous = pipeline.lora_adapters["adapter"]
    # Exercise rollback both when the replacement itself is invalid and when a later adapter is invalid.
    replacement = str(tmp_path / "new.safetensors")
    prefix = "unmapped" if invalid == "unknown_layout" else "linear"
    save_file(
        {k.replace("linear", prefix) + ".weight": v * 2 for k, v in previous.items()},
        replacement,
    )
    invalid_weights = {
        "unknown_layout": previous,
        "wrong_target": {k.replace("linear", "other"): v for k, v in previous.items()},
        "missing_B": {"linear.lora_A": previous["linear.lora_A"]},
        "offset_only": {"linear.lora_output_offset": torch.ones(2)},
        "missing_target": previous,
    }
    pipeline.lora_adapters["second"] = invalid_weights[invalid]
    pipeline.loaded_adapter_paths["second"] = "/second"
    x = torch.ones(1, 2)
    with patch(_RANK_PATCH, return_value=0), torch.no_grad():
        base = layer(x)
        pipeline.set_lora("adapter", target="transformer", merge_mode="merge")
        original = layer(x)
        assert not torch.equal(original, base)
        with pytest.raises(
            ValueError, match="no matching A/B pair|critic .*does not exist"
        ):
            pipeline.set_lora(
                ["adapter", "second"],
                [replacement, None],
                target=[
                    "transformer",
                    "critic" if invalid == "missing_target" else "transformer",
                ],
                merge_mode="merge",
            )
        assert pipeline.lora_adapters["adapter"] is previous
        assert pipeline.loaded_adapter_paths["adapter"] == "/adapter"
        assert "adapter" not in pipeline.loaded_adapter_files
        assert pipeline.get_lora_status()["active"]["transformer"][0]["nicknames"] == [
            "adapter"
        ]
        torch.testing.assert_close(layer(x), original, rtol=0, atol=0)


def test_set_lora_requires_one_applicable_layer_across_selected_components(
    file_lora_pipeline, tmp_path
):
    pipeline = file_lora_pipeline
    layer = pipeline.lora_layers["linear"]
    pipeline.lora_layers = {}
    with patch(_RANK_PATCH, return_value=0):
        with pytest.raises(ValueError, match="no matching A/B pair on target 'all'"):
            pipeline.set_lora("adapter")
        pipeline.lora_layers_transformer_2 = {"linear": layer}
        pipeline.modules["transformer_2"] = torch.nn.Module()
        path = str(tmp_path / "partial.safetensors")
        weights = pipeline.lora_adapters["adapter"] | {
            "excluded.lora_A": torch.ones(1, 2)
        }
        save_file({k + ".weight": v for k, v in weights.items()}, path)
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline.logger.info"
        ) as info:
            pipeline.set_lora("adapter", path, target="all", merge_mode="merge")
        assert any(call.args[-1] == "excluded" for call in info.call_args_list)
        assert layer.merged


@pytest.mark.parametrize("operation", ["set", "merge", "unmerge", "deactivate"])
@torch.no_grad()
def test_lora_mutations_preserve_independent_conditioning(operation):
    layer = _make_layer()
    pipeline = _make_pipeline(layer)
    pipeline.modules["transformer"].add_module("linear", layer)
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    encoder = torch.nn.Linear(2, 2).eval()
    cache = ConditioningCache(1024)
    x = torch.ones(1, 2)
    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora("adapter", merge_mode="dynamic")
        cache.run(encoder, "forward", (x,), {}, lambda: encoder(x))
        cache.run(layer, "forward", (x,), {}, lambda: x.clone())
        if operation == "set":
            pipeline.set_lora("adapter", strength=0.5, merge_mode="dynamic")
        elif operation == "merge":
            pipeline.merge_lora_weights()
        elif operation == "unmerge":
            pipeline.unmerge_lora_weights()
        else:
            pipeline.deactivate_lora_weights()
        cached = cache.run(encoder, "forward", (x,), {}, lambda: encoder(x))
        cache.run(layer, "forward", (x,), {}, lambda: x.clone())
    torch.testing.assert_close(cached, encoder(x), rtol=0, atol=0)
    assert cache.hits == 1
    assert cache.misses == 3


def test_merge_cache_only_accepts_cpu_backed_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(tmp_path / "cache"))
    pipeline = _make_pipeline(_make_layer())
    for name in ("high.safetensors", "low.safetensors"):
        save_file({"linear.lora_A.weight": torch.ones(1, 2)}, tmp_path / name)
    pipeline.loaded_adapter_files["adapter"] = str(tmp_path / "high.safetensors")

    def cache_root():
        cache = pipeline._merge_cache_for(
            "transformer", pipeline.lora_layers, ["adapter"], [1.0], enabled=True
        )
        assert cache is not None
        return cache.root

    # Another file from the same repo, the adapter's alpha and its PEFT config
    # all change the merged delta, so each must change the key.
    roots = {cache_root()}
    pipeline.loaded_adapter_files["adapter"] = str(tmp_path / "low.safetensors")
    roots.add(cache_root())
    pipeline.loaded_adapter_alphas["adapter"] = 16
    roots.add(cache_root())
    assert len(roots) == 3

    # Editing the config on disk must not move the key until the adapter is
    # reloaded, since the loaded weights were normalized with the old config.
    before = cache_root()
    (tmp_path / "adapter_config.json").write_text('{"use_rslora": true}')
    assert cache_root() == before
    pipeline.loaded_adapter_configs["adapter"] = load_peft_config(
        str(tmp_path / "low.safetensors")
    )
    assert cache_root() != before

    resident_layer = BaseLayerWithLoRA(torch.nn.Linear(2, 2, bias=False, device="meta"))
    resident_cache = pipeline._merge_cache_for(
        "transformer",
        {"linear": resident_layer},
        ["adapter"],
        [1.0],
        enabled=True,
    )
    assert resident_cache is None


@pytest.mark.parametrize("column_parallel", [False, True])
def test_dynamic_lora_releases_rebound_base_storage(column_parallel):
    if column_parallel:
        group = SimpleNamespace(world_size=1, rank_in_group=0)
        base = linear.ColumnParallelLinear(4, 4, bias=False, tp_group=group)
    else:
        base = torch.nn.Linear(4, 4, bias=False)
    old_storage = StorageWeakRef(base.weight.untyped_storage())
    layer = wrap_with_lora_layer(base, lora_rank=1, lora_alpha=1)
    layer.set_lora_weights(torch.ones(1, 4), torch.ones(4, 1), merge_weights=False)
    # Offload and IPC can rebind the parameter after the wrapper was installed.
    base.weight.data = torch.full_like(base.weight, 2)
    assert layer.cpu_weight is None
    assert old_storage.expired()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_set_lora_dynamic_merge_dynamic_roundtrip(device):
    layer = wrap_with_lora_layer(torch.nn.Linear(2, 2, bias=False, device=device))
    pipeline = _make_pipeline(layer)
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    original = layer.weight.detach().clone()
    x = torch.tensor([[1.0, 2.0]], device=device)
    pipeline.lora_adapters["adapter"] = {
        name: tensor.to(device)
        for name, tensor in pipeline.lora_adapters["adapter"].items()
    }
    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora("adapter", strength=0.5)
        assert layer.cpu_weight is None
        expected = x @ original.T + 1.5
        torch.testing.assert_close(layer(x), expected)
        pipeline.set_lora("adapter", strength=0.5, merge_mode="merge")
        assert layer.merged
        torch.testing.assert_close(layer.cpu_weight, original.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(layer(x), expected)
        pipeline.set_lora("adapter", strength=0.5, merge_mode="dynamic")
        assert not layer.merged and layer.cpu_weight is None
        torch.testing.assert_close(layer.weight, original, rtol=0, atol=0)
        torch.testing.assert_close(layer(x), expected)


def test_quantized_base_uses_dynamic_lora_in_auto_mode():
    with patch(
        "sglang.multimodal_gen.runtime.layers.quantization.fp8."
        "get_tensor_model_parallel_world_size",
        return_value=1,
    ):
        base_layer = ReplicatedLinear(
            2,
            2,
            bias=False,
            quant_config=Fp8Config(is_checkpoint_fp8_serialized=True),
        )
    layer = BaseLayerWithLoRA(base_layer)
    pipeline = _make_pipeline(layer)

    assert not pipeline._should_merge_lora_for_layers(
        "transformer", {"linear": layer}, "auto"
    )
    with pytest.raises(ValueError, match="use merge mode 'dynamic'"):
        pipeline._should_merge_lora_for_layers(
            "transformer", {"linear": layer}, "merge"
        )


@pytest.fixture(params=["reference", "native"])
def amx_lora_pipeline(request, monkeypatch):
    if request.param == "native" and not cpu_has_amx_support():
        pytest.skip("Native packed GEMM requires the CPU AMX backend")
    if request.param == "reference":

        def pack(weight):
            n, k = weight.shape
            return (
                weight.view(n, k // 2, 2).transpose(0, 1).contiguous().view_as(weight)
            )

        def packed_linear(x, weight, bias, is_vnni):
            n, k = weight.shape
            dense = weight.view(k // 2, n, 2).transpose(0, 1).reshape(n, k)
            return F.linear(x, dense, bias)

        monkeypatch.setattr(
            torch.ops.sgl_kernel, "convert_weight_packed", pack, raising=False
        )
        monkeypatch.setattr(
            torch.ops.sgl_kernel,
            "weight_packed_linear",
            packed_linear,
            raising=False,
        )
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    monkeypatch.setattr(amx_utils, "cpu_has_amx_support", lambda: True)
    base = ReplicatedLinear(
        input_size=32, output_size=16, bias=False, params_dtype=torch.bfloat16
    )
    dense = torch.zeros_like(base.weight)
    dense[2, 7] = 0.5
    dense[3, 5] = 1.0
    with torch.no_grad():
        base.weight.copy_(dense)
    base.quant_method.process_weights_after_loading(base)
    layer = wrap_with_lora_layer(base, lora_rank=1, lora_alpha=1)
    pipeline = _make_pipeline(layer)
    pipeline.auto_merge_rounding_loss = {}
    pipeline.server_args.lora_merge_mode = "auto"
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    a = torch.zeros(1, 32, dtype=torch.bfloat16)
    b = torch.zeros(16, 1, dtype=torch.bfloat16)
    a[0, 7] = 1.0
    b[2, 0] = 1.0
    pipeline.lora_adapters["adapter"]["linear.lora_A"] = a
    pipeline.lora_adapters["adapter"]["linear.lora_B"] = b
    return pipeline, layer, dense, a, b


def test_amx_lora_lifecycle_preserves_packed_base(amx_lora_pipeline):
    """AMX LoRA activation and unmerge must not write dense deltas into packed storage."""
    pipeline, layer, dense, a, b = amx_lora_pipeline
    packed = layer.weight.detach().clone()
    x = torch.eye(32, dtype=dense.dtype).view(2, 16, 32)
    baseline = F.linear(x, dense)
    delta = F.linear(F.linear(x, a), b)
    with (
        patch(_RANK_PATCH, return_value=0),
        torch.compiler.set_stance("force_eager"),
        torch.inference_mode(),
    ):
        pipeline.set_lora("adapter", strength=0.75, merge_mode="auto")
        actual, _ = layer(x)
        torch.testing.assert_close(actual, baseline + 0.75 * delta, rtol=0, atol=0)
        assert not layer.merged
        assert not pipeline.is_lora_merged["transformer"]
        torch.testing.assert_close(layer.weight, packed, rtol=0, atol=0)

        pipeline.merge_lora_weights(strength=0.5)
        actual, _ = layer(x)
        torch.testing.assert_close(actual, baseline + 0.5 * delta, rtol=0, atol=0)
        assert not layer.merged
        torch.testing.assert_close(layer.weight, packed, rtol=0, atol=0)

        pipeline.unmerge_lora_weights()
        pipeline.unmerge_lora_weights()
        actual, _ = layer(x)
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        torch.testing.assert_close(layer.weight, packed, rtol=0, atol=0)

        pipeline.set_lora("adapter", strength=0.25, merge_mode="auto")
        actual, _ = layer(x)
        torch.testing.assert_close(actual, baseline + 0.25 * delta, rtol=0, atol=0)
        torch.testing.assert_close(layer.weight, packed, rtol=0, atol=0)


@pytest.mark.parametrize("amx_lora_pipeline", ["reference"], indirect=True)
def test_amx_lora_pipeline_rejects_explicit_merge(amx_lora_pipeline):
    """Pipeline merge requests must reject AMX storage without corrupting the active adapter."""
    pipeline, layer, dense, a, b = amx_lora_pipeline
    packed = layer.weight.detach().clone()
    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora("adapter", strength=0.5, merge_mode="dynamic")
        with pytest.raises(ValueError, match="use merge mode 'dynamic'"):
            pipeline.set_lora("adapter", merge_mode="merge")
    pipeline.server_args.lora_merge_mode = "merge"
    with pytest.raises(ValueError, match="use merge mode 'dynamic'"):
        pipeline.merge_lora_weights()
    torch.testing.assert_close(layer.weight, packed, rtol=0, atol=0)
    assert not layer.merged
    x = torch.eye(32, dtype=dense.dtype)
    with torch.compiler.set_stance("force_eager"), torch.inference_mode():
        actual, _ = layer(x)
    expected = F.linear(x, dense) + 0.5 * F.linear(F.linear(x, a), b)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_amx_ineligible_dense_layer_still_merges_and_unmerges(monkeypatch):
    """An AMX-capable host must not disable LoRA merging for weights left dense."""
    monkeypatch.setattr(linear, "USE_CPU_AMX", True)
    monkeypatch.setattr(amx_utils, "cpu_has_amx_support", lambda: True)
    base = ReplicatedLinear(
        input_size=31, output_size=16, bias=False, params_dtype=torch.bfloat16
    )
    with torch.no_grad():
        base.weight.zero_()
    base.quant_method.process_weights_after_loading(base)
    layer = wrap_with_lora_layer(base, lora_rank=1, lora_alpha=1)
    a = torch.ones(1, 31, dtype=torch.bfloat16)
    b = torch.ones(16, 1, dtype=torch.bfloat16)
    layer.set_lora_weights(A=a, B=b, merge_weights=True)
    torch.testing.assert_close(layer.weight, b @ a, rtol=0, atol=0)
    layer.unmerge_lora_weights()
    torch.testing.assert_close(
        layer.weight, torch.zeros_like(layer.weight), rtol=0, atol=0
    )


def test_dynamic_lora_reactivates_cached_layers_without_weight_update_context():
    layer = _make_layer()
    pipeline = _make_pipeline(layer)
    pipeline.lora_layers["uncovered"] = _make_layer()
    context_calls = 0

    @contextmanager
    def counted_context(*args, **kwargs):
        nonlocal context_calls
        context_calls += 1
        yield []

    pipeline._temporarily_disable_offload = counted_context

    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter",
            "/adapter",
            target="transformer",
            strength=0.75,
            merge_mode="dynamic",
        )

    first_lora_a = layer.lora_A
    first_lora_b = layer.lora_B
    assert context_calls == 0
    assert not layer.disable_lora

    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    pipeline.deactivate_lora_weights("transformer")
    assert layer.disable_lora

    def fail_apply(*args, **kwargs):
        raise AssertionError("cached dynamic LoRA should not rebuild weights")

    context_calls = 0
    pipeline._temporarily_disable_offload = counted_context
    pipeline._apply_lora_to_layers = fail_apply

    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter",
            None,
            target="transformer",
            strength=0.75,
            merge_mode="dynamic",
        )

    assert context_calls == 0
    assert not layer.disable_lora
    assert layer.lora_A is first_lora_a
    assert layer.lora_B is first_lora_b


def test_merged_lora_still_uses_weight_update_context():
    layer = _make_layer()
    pipeline = _make_pipeline(layer)
    context_calls = 0

    @contextmanager
    def counted_context(*args, **kwargs):
        nonlocal context_calls
        context_calls += 1
        yield []

    pipeline._temporarily_disable_offload = counted_context

    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter",
            "/adapter",
            target="transformer",
            strength=1.0,
            merge_mode="merge",
        )

    assert context_calls == 1
    assert layer.merged
    assert pipeline.is_lora_merged["transformer"]


def test_ipc_lora_sync_updates_pipeline_state():
    """After an IPC LoRA sync, set_lora must reapply and unmerge must restore base."""
    layer = _make_layer()
    base_weight = layer.base_layer.weight.detach().clone()
    pipeline = _make_pipeline(layer)
    pipeline.server_args.lora_merge_mode = "merge"
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])

    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter", "/adapter", target="transformer", merge_mode="merge"
        )
    synced = [
        ("linear.lora_A", torch.full((1, 2), 3.0)),
        ("linear.lora_B", torch.ones(2, 1)),
    ]
    ok, message = WeightsUpdater(pipeline).update_weights_from_tensor(
        {"transformer": synced}, weight_update_mode="lora_merge"
    )
    assert ok, message
    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter", "/adapter", target="transformer", merge_mode="merge"
        )
    torch.testing.assert_close(layer.base_layer.weight, base_weight + 1)

    pipeline.unmerge_lora_weights()
    torch.testing.assert_close(layer.base_layer.weight, base_weight)


@pytest.mark.parametrize("merge_mode", ["merge", "dynamic"])
def test_ipc_lora_sync_reconciles_layers_omitted_from_payload(merge_mode):
    """A partial IPC sync must disable omitted layers and not leave them merged."""
    layer, other = _make_layer(), _make_layer()
    base_weight = other.base_layer.weight.detach().clone()
    pipeline = _make_pipeline(layer)
    pipeline.lora_layers["other"] = other
    pipeline.lora_adapters["adapter"]["other.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["adapter"]["other.lora_B"] = torch.ones(2, 1)
    pipeline.server_args.lora_merge_mode = merge_mode
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])

    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter", "/adapter", target="transformer", merge_mode=merge_mode
        )
    expect_merged = merge_mode == "merge"
    assert layer.merged == expect_merged and other.merged == expect_merged
    assert not other.disable_lora

    synced = [
        ("linear.lora_A", torch.full((1, 2), 3.0)),
        ("linear.lora_B", torch.ones(2, 1)),
    ]
    ok, message = WeightsUpdater(pipeline).update_weights_from_tensor(
        {"transformer": synced}, weight_update_mode="lora_merge"
    )
    assert ok, message
    assert not other.merged
    assert other.disable_lora
    assert not layer.disable_lora
    torch.testing.assert_close(other.base_layer.weight, base_weight)
    assert pipeline.is_lora_merged["transformer"] == layer.merged

    pipeline.unmerge_lora_weights()
    torch.testing.assert_close(other.base_layer.weight, base_weight)


def test_repeated_auto_lora_kept_unmerged_is_skipped():
    layer = BaseLayerWithLoRA(torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16))
    pipeline = _make_pipeline(layer)
    g = torch.Generator().manual_seed(0)
    pipeline.lora_adapters["adapter"]["linear.lora_A"] = torch.randn(8, 64, generator=g)
    pipeline.lora_adapters["adapter"]["linear.lora_B"] = 1e-5 * torch.randn(
        96, 8, generator=g
    )
    pipeline.auto_merge_rounding_loss = {}
    contexts = []
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: (
        contexts.append(1) or nullcontext([])
    )

    def set_auto():
        with patch(_RANK_PATCH, return_value=0):
            pipeline.set_lora("adapter", None, target="transformer", merge_mode="auto")

    set_auto()
    assert not layer.merged  # the update is below a BF16 ulp
    set_auto()
    assert not layer.merged
    assert len(contexts) == 1  # an unchanged request skips the weight update


def test_lora_critic_is_covered_by_all_and_packed_checks():
    pipeline = _make_pipeline(_make_layer())
    critic = torch.nn.Module()
    critic.register_parameter(
        "qweight", torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    )
    pipeline.modules["fake_score_transformer"] = critic
    pipeline.is_target_layer = lambda name: True
    with pytest.raises(ValueError, match="fake_score_transformer"):
        pipeline._reject_lora_on_packed_weights()

    critic.disable_offload = critic.enable_offload = lambda: None
    with (
        patch(
            "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline."
            "is_layerwise_offloaded_module",
            side_effect=lambda module: module is critic,
        ),
        pipeline._temporarily_disable_offload(
            target="all", use_module_names_only=True
        ) as disabled,
    ):
        assert disabled == [critic]


def test_lora_alpha_override_updates_cached_adapter_scale():
    layer = _make_layer()
    pipeline = _make_pipeline(layer)

    pipeline.load_lora_adapter = lambda path, nickname, rank, lora_alpha: (
        pipeline.loaded_adapter_alphas.update({nickname: lora_alpha})
    )

    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            "adapter",
            None,
            target="transformer",
            strength=1.0,
            merge_mode="dynamic",
            lora_alpha=8,
        )

    assert pipeline.loaded_adapter_alphas["adapter"] == 8
    assert layer.lora_rank == 1
    assert layer.lora_alpha == 8


def test_dynamic_lora_switch_same_path_different_alpha_reapplies_scale(
    file_lora_pipeline, tmp_path
):
    """Switching between cached nicknames sharing a path must apply the target nickname's alpha."""
    adapter_path = str(tmp_path / "shared.safetensors")
    save_file(
        {
            "linear.lora_A.weight": torch.eye(8),
            "linear.lora_B.weight": torch.eye(8),
        },
        adapter_path,
    )
    base = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        base.weight.zero_()
    layer = wrap_with_lora_layer(base)
    pipeline = file_lora_pipeline
    pipeline.lora_layers = {"linear": layer}
    pipeline.lora_adapters.clear()
    pipeline.loaded_adapter_paths.clear()
    pipeline.loaded_adapter_alphas.clear()

    x = torch.ones(1, 8)
    with torch.compiler.set_stance("force_eager"), torch.no_grad():
        pipeline.set_lora(
            "adapter_a",
            adapter_path,
            target="transformer",
            strength=1.0,
            lora_alpha=8,
            merge_mode="dynamic",
        )
        torch.testing.assert_close(layer(x), x, rtol=0, atol=0)

        pipeline.set_lora(
            "adapter_b",
            adapter_path,
            target="transformer",
            strength=1.0,
            lora_alpha=16,
            merge_mode="dynamic",
        )
        torch.testing.assert_close(layer(x), 2.0 * x, rtol=0, atol=0)

        # Switching back to cached adapter_a at strength=0.5 must restore alpha=8 (scale 0.5, not 1.0).
        pipeline.set_lora(
            "adapter_a",
            adapter_path,
            target="transformer",
            strength=0.5,
            merge_mode="dynamic",
        )
        assert layer.lora_alpha == 8
        torch.testing.assert_close(layer(x), 0.5 * x, rtol=0, atol=0)

        # Updating only strength on the already-installed adapter_a still uses in-place reactivation.
        installed_a = layer.lora_A
        pipeline.set_lora(
            "adapter_a",
            None,
            target="transformer",
            strength=0.25,
            merge_mode="dynamic",
        )
        assert layer.lora_A is installed_a
        torch.testing.assert_close(layer(x), 0.25 * x, rtol=0, atol=0)


def _rank0_download_fails(rank, init_method):
    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        parallel_state.init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=init_method,
            backend="gloo",
            timeout=30,
        )
    try:
        pipeline = _make_pipeline(_make_layer())
        pipeline.server_args.lora_path = None
        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline.maybe_download_lora",
                side_effect=(
                    OSError("404 org/typo")
                    if rank == 0
                    else AssertionError("rank 1 must not download")
                ),
            ),
            pytest.raises(OSError if rank == 0 else RuntimeError, match="404 org/typo"),
        ):
            pipeline.load_lora_adapter("org/typo", "typo", rank=rank)
    finally:
        parallel_state.destroy_distributed_environment()


def test_rank0_download_failure_raises_on_every_rank(tmp_path):
    """A failed rank-0 LoRA download must fail every rank, not hang the others."""
    mp.spawn(
        _rank0_download_fails,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )


def test_fractional_layer_alpha_scales_merged_delta():
    layer = _make_layer()
    base = layer.base_layer.weight.detach().clone()
    pipeline = _make_pipeline(layer)
    pipeline.lora_adapters["adapter"]["linear.alpha"] = torch.tensor(0.5)

    with patch(_RANK_PATCH, return_value=0):
        pipeline._apply_lora_to_layers(
            pipeline.lora_layers, ["adapter"], ["/adapter"], 0, [1.0]
        )

    torch.testing.assert_close(layer.base_layer.weight, base + 0.5)


def test_lora_tree_url_selects_one_pinned_weight(tmp_path):
    weight_name = "adapter-v4.safetensors"
    adapter_dir = tmp_path / "adapters"
    adapter_dir.mkdir()
    weight_path = adapter_dir / weight_name
    weight_path.touch()
    model_info = SimpleNamespace(
        sha="immutable-sha",
        siblings=[
            SimpleNamespace(rfilename="adapters/adapter-v3.safetensors"),
            SimpleNamespace(rfilename="adapters/adapter-v4.safetensors"),
        ],
    )

    download_target = (
        "sglang.multimodal_gen.runtime.loader.weights.hub.maybe_download_model"
    )
    with (
        patch(
            "sglang.multimodal_gen.runtime.loader.weights.source.HfApi.model_info",
            return_value=model_info,
        ),
        patch(download_target, return_value=str(tmp_path)) as download,
    ):
        actual = maybe_download_lora(
            "https://huggingface.co/org/multi-adapter/tree/main/adapters",
            weight_name=weight_name,
        )

    assert actual == str(weight_path)
    assert download.call_args.args[0] == "org/multi-adapter"
    assert download.call_args.kwargs["revision"] == "immutable-sha"
    assert download.call_args.kwargs["allow_patterns"] == [
        "*.json",
        "adapters/*.json",
        f"adapters/{weight_name}",
    ]


def test_lora_exact_file_url_needs_no_weight_name(tmp_path):
    weight_path = tmp_path / "adapter.safetensors"
    weight_path.touch()
    model_info = SimpleNamespace(
        sha="immutable-sha",
        siblings=[
            SimpleNamespace(rfilename="adapter.safetensors"),
            SimpleNamespace(rfilename="other.safetensors"),
        ],
    )

    download_target = (
        "sglang.multimodal_gen.runtime.loader.weights.hub.maybe_download_model"
    )
    with (
        patch(
            "sglang.multimodal_gen.runtime.loader.weights.source.HfApi.model_info",
            return_value=model_info,
        ),
        patch(download_target, return_value=str(tmp_path)) as download,
    ):
        actual = maybe_download_lora(
            "https://huggingface.co/org/multi-adapter/resolve/main/adapter.safetensors"
        )

    assert actual == str(weight_path)
    assert download.call_args.kwargs["allow_patterns"] == [
        "*.json",
        "adapter.safetensors",
    ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("offloaded", [False, True])
def test_merge_restores_exact_base_after_strength_changes(dtype, offloaded):
    torch.manual_seed(0)
    base = torch.nn.Linear(4, 4, bias=False, dtype=dtype)
    layer = wrap_with_lora_layer(base, lora_rank=2, lora_alpha=2)
    assert layer.cpu_weight is None
    base.weight.data = torch.randn_like(base.weight)
    original = base.weight.detach().clone()
    stored = base.weight.detach()
    if offloaded:
        base._packed_weight_cpu = stored
        base.weight.data = torch.empty(1, dtype=dtype)
    A = torch.randn(2, 4)
    B = torch.randn(4, 2)
    layer.set_lora_weights(A, B, clear_existing=True, merge_weights=False)
    assert layer.cpu_weight is None
    for strength in (1.0, 0.0, 0.5, 1.0):
        layer.set_lora_weights(
            A, B, strength=strength, clear_existing=True, merge_weights=True
        )
        assert layer.merged
        torch.testing.assert_close(layer.cpu_weight, original, rtol=0, atol=0)
        if strength == 0:
            torch.testing.assert_close(stored, original, rtol=0, atol=0)
        else:
            assert not torch.equal(stored, original)
    layer.unmerge_lora_weights()
    torch.testing.assert_close(stored, original, rtol=0, atol=0)
    assert not layer.merged


def test_cached_merge_restores_untouched_base_view():
    base = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    original = base.weight.detach().clone()
    layer = wrap_with_lora_layer(base, lora_rank=2, lora_alpha=2)
    layer.set_lora_weights(torch.ones(2, 4), torch.ones(4, 2), merge_weights=False)
    base_view = base.weight.detach()
    layer.install_merged_weight(original + 2, base_view)
    assert layer.cpu_weight.data_ptr() == base_view.data_ptr()
    torch.testing.assert_close(layer.cpu_weight, original, rtol=0, atol=0)
    layer.unmerge_lora_weights()
    torch.testing.assert_close(base.weight, original, rtol=0, atol=0)
    layer.merge_lora_weights(strength=0.5)
    layer.unmerge_lora_weights()
    torch.testing.assert_close(base.weight, original, rtol=0, atol=0)


# "b" skips x; "c" covers x after it, so x must hold "c" alone, not "a" + "c".
@pytest.mark.parametrize(("new", "delta_x"), [(["b"], 0.0), (["b", "c"], 2.0)])
def test_switching_adapters_unmerges_layers_the_new_adapter_skips(new, delta_x):
    layer_x, layer_y = _make_layer(), _make_layer()
    base_x = layer_x.base_layer.weight.detach().clone()
    pipeline = _make_pipeline(layer_x)
    pipeline.lora_layers = {"x": layer_x, "y": layer_y}
    pipeline.lora_adapters["a"]["x.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["a"]["x.lora_B"] = torch.ones(2, 1)
    pipeline.lora_adapters["b"]["y.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["b"]["y.lora_B"] = torch.ones(2, 1)
    pipeline.lora_adapters["c"]["x.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["c"]["x.lora_B"] = torch.full((2, 1), 2.0)

    with patch(_RANK_PATCH, return_value=0):
        pipeline._apply_lora_to_layers(
            pipeline.lora_layers, ["a"], ["/a"], 0, [1.0], clear_existing=True
        )
        assert not torch.equal(layer_x.base_layer.weight, base_x)
        pipeline._apply_lora_to_layers(
            pipeline.lora_layers,
            new,
            [f"/{n}" for n in new],
            0,
            [1.0] * len(new),
            clear_existing=True,
        )

    assert len(layer_x.lora_weights_list) == (1 if delta_x else 0)
    x = torch.randn(3, 2)
    torch.testing.assert_close(layer_x(x), x @ (base_x + delta_x).T)


def test_unmerge_restores_base_even_when_lora_disabled():
    layer = _make_layer()
    base = layer.base_layer.weight.detach().clone()
    layer.set_lora_weights(torch.ones(1, 2), torch.ones(2, 1), merge_weights=True)
    layer.disable_lora = True

    layer.unmerge_lora_weights()

    assert not layer.merged
    torch.testing.assert_close(layer.base_layer.weight, base)


def test_merge_cache_merges_layers_the_last_adapter_skips(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(tmp_path))
    layer_x, layer_y = _make_layer(), _make_layer()
    base_x = layer_x.base_layer.weight.detach().clone()
    pipeline = _make_pipeline(layer_x)
    pipeline.lora_layers = {"x": layer_x, "y": layer_y}
    pipeline.lora_adapters["a"]["x.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["a"]["x.lora_B"] = torch.ones(2, 1)
    pipeline.lora_adapters["b"]["y.lora_A"] = torch.ones(1, 2)
    pipeline.lora_adapters["b"]["y.lora_B"] = torch.ones(2, 1)

    with patch(_RANK_PATCH, return_value=0):
        pipeline._apply_lora_to_layers(
            pipeline.lora_layers,
            ["a", "b"],
            ["/a", "/b"],
            0,
            [1.0, 1.0],
            merge_cache=LoraMergeCache("k", expected_bytes=1),
        )

    assert layer_x.merged
    x = torch.randn(3, 2)
    torch.testing.assert_close(layer_x(x), x @ (base_x + 1).T)


def test_merge_strength_override_applies_to_every_adapter():
    layer = _make_layer()
    base = layer.base_layer.weight.detach().clone()
    pipeline = _make_pipeline(layer)
    pipeline.server_args.lora_merge_mode = "merge"
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    pipeline.loaded_adapter_paths["second"] = "/second"
    pipeline.loaded_adapter_alphas["second"] = None
    pipeline.lora_adapters["second"] = pipeline.lora_adapters["adapter"]
    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora(
            ["adapter", "second"],
            [None, None],
            target="transformer",
            strength=[0.5, 1.0],
            merge_mode="merge",
        )
        torch.testing.assert_close(layer.base_layer.weight, base + 1.5)
        # 0.5 equals only the first adapter's strength; the merge must not skip.
        pipeline.merge_lora_weights("transformer", strength=0.5)

    torch.testing.assert_close(layer.base_layer.weight, base + 1.0)
    assert pipeline.cur_adapter_config["transformer"] == (
        ["adapter", "second"],
        [0.5, 0.5],
    )


def test_set_lora_all_updates_every_module_that_differs():
    pipeline = _make_pipeline(_make_layer())
    pipeline._temporarily_disable_offload = lambda *args, **kwargs: nullcontext([])
    pipeline.modules["transformer_2"] = torch.nn.Module()
    pipeline.lora_layers_transformer_2 = {"linear": _make_layer()}
    pipeline.loaded_adapter_paths["low"] = "/low"
    pipeline.loaded_adapter_alphas["low"] = None
    pipeline.lora_adapters["low"] = pipeline.lora_adapters["adapter"]
    with patch(_RANK_PATCH, return_value=0):
        pipeline.set_lora("adapter", target="transformer", merge_mode="dynamic")
        pipeline.set_lora("low", target="transformer_2", merge_mode="dynamic")
        pipeline.set_lora("adapter", target="all", merge_mode="dynamic")

    assert pipeline.cur_adapter_name["transformer_2"] == "adapter"


def test_set_lora_reused_nickname_with_new_file_reapplies_stale_stage(
    file_lora_pipeline, tmp_path
):
    """Reusing one nickname across stages with a new file must update the stale stage on target='all'."""
    path_a = str(tmp_path / "adapter_a.safetensors")
    path_b = str(tmp_path / "adapter_b.safetensors")
    save_file(
        {
            "linear.lora_A.weight": torch.ones((1, 2)),
            "linear.lora_B.weight": torch.full((2, 1), 2.0),
        },
        path_a,
    )
    save_file(
        {
            "linear.lora_A.weight": torch.ones((1, 2)),
            "linear.lora_B.weight": torch.full((2, 1), 5.0),
        },
        path_b,
    )
    layer1 = wrap_with_lora_layer(torch.nn.Linear(2, 2, bias=False))
    layer2 = wrap_with_lora_layer(torch.nn.Linear(2, 2, bias=False))
    file_lora_pipeline.lora_layers = {"linear": layer1}
    file_lora_pipeline.modules["transformer_2"] = torch.nn.Module()
    file_lora_pipeline.lora_layers_transformer_2 = {"linear": layer2}
    file_lora_pipeline.lora_adapters.clear()
    file_lora_pipeline.loaded_adapter_paths.clear()
    file_lora_pipeline.loaded_adapter_alphas.clear()

    base1 = layer1.base_layer.weight.detach().clone()
    base2 = layer2.base_layer.weight.detach().clone()
    x = torch.tensor([[1.0, 1.0]])

    with (
        patch(_RANK_PATCH, return_value=0),
        torch.compiler.set_stance("force_eager"),
        torch.no_grad(),
    ):
        file_lora_pipeline.set_lora(
            "x", path_a, target="transformer", strength=1.0, merge_mode="dynamic"
        )
        file_lora_pipeline.set_lora(
            "x", path_b, target="transformer_2", strength=0.5, merge_mode="dynamic"
        )
        file_lora_pipeline.set_lora(
            "x", path_b, target="all", strength=1.0, merge_mode="dynamic"
        )

        expected_delta_b = x @ torch.ones((1, 2)).T @ torch.full((2, 1), 5.0).T
        torch.testing.assert_close(layer1(x), x @ base1.T + expected_delta_b)
        torch.testing.assert_close(layer2(x), x @ base2.T + expected_delta_b)
        assert file_lora_pipeline.cur_adapter_path["transformer"] == path_b
        assert file_lora_pipeline.cur_adapter_path["transformer_2"] == path_b

        # Same path with a new alpha loaded on transformer_2 must also update transformer.
        file_lora_pipeline.set_lora(
            "x",
            path_b,
            target="transformer_2",
            strength=0.5,
            lora_alpha=2,
            merge_mode="dynamic",
        )
        file_lora_pipeline.set_lora(
            "x", path_b, target="all", strength=1.0, merge_mode="dynamic"
        )
        torch.testing.assert_close(layer1(x), x @ base1.T + 2.0 * expected_delta_b)
        torch.testing.assert_close(layer2(x), x @ base2.T + 2.0 * expected_delta_b)


def test_critic_offload_lookup_uses_fake_score_transformer():
    pipeline = _make_pipeline(_make_layer())
    critic = torch.nn.Module()
    pipeline.modules["fake_score_transformer"] = critic
    pipeline.modules["transformer_2"] = torch.nn.Module()
    pipeline.lora_layers_transformer_2 = {"linear": _make_layer()}
    disable_calls: list[list[str]] = []

    @contextmanager
    def record_disable(*, target_modules=None, **_kwargs):
        disable_calls.append([name for name, _ in (target_modules or ())])
        yield []

    pipeline._temporarily_disable_offload = record_disable
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline."
        "is_layerwise_offloaded_module",
        side_effect=lambda module: module is critic,
    ):
        with pipeline._weight_update_context([("critic", {})]):
            pass
        assert disable_calls == []
        assert not pipeline._needs_lora_weight_update_context(
            [("critic", {}), ("transformer_2", pipeline.lora_layers_transformer_2)],
            {"critic": False, "transformer_2": False},
        )
        with pipeline._weight_update_context([("transformer", pipeline.lora_layers)]):
            pass
        assert disable_calls == [["transformer"]]


def test_merge_cache_key_uses_the_fingerprint_taken_at_load(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(tmp_path / "cache"))
    pipeline = _make_pipeline(_make_layer())
    adapter = tmp_path / "adapter.safetensors"
    save_file({"linear.lora_A.weight": torch.ones(1, 2)}, adapter)
    stat = adapter.stat()
    pipeline.loaded_adapter_files["adapter"] = str(adapter)
    pipeline.loaded_adapter_fingerprints["adapter"] = (stat.st_size, stat.st_mtime_ns)

    def cache_root():
        cache = pipeline._merge_cache_for(
            "transformer", pipeline.lora_layers, ["adapter"], [1.0], enabled=True
        )
        return cache.root

    before = cache_root()
    # Replacing the file after load must not move the key of the loaded weights.
    save_file({"linear.lora_A.weight": torch.zeros(3, 2)}, adapter)
    assert cache_root() == before
    # Reloading snapshots the replacement, which then gets its own key.
    stat = adapter.stat()
    pipeline.loaded_adapter_fingerprints["adapter"] = (stat.st_size, stat.st_mtime_ns)
    assert cache_root() != before


def test_reads_short_adapter_metadata_only(tmp_path):
    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
        _read_adapter_metadata,
    )

    path = str(tmp_path / "ic_lora.safetensors")
    save_file(
        {"a": torch.zeros(1)},
        path,
        metadata={"reference_downscale_factor": "2", "license": "x" * 4096},
    )
    assert _read_adapter_metadata(path) == {"reference_downscale_factor": "2"}
    assert _read_adapter_metadata(str(tmp_path / "missing.safetensors")) == {}


def test_active_adapter_metadata_follows_active_adapters():
    pipeline = _make_pipeline(_make_layer())
    assert pipeline.get_active_adapter_metadata() == []
    assert LoRAPipeline.loaded_adapter_metadata == {}

    pipeline.loaded_adapter_metadata = {"ic": {"reference_downscale_factor": "2"}}
    pipeline.cur_adapter_config = {"transformer": (["ic", "other"], [1.0, 0.5])}
    assert pipeline.get_active_adapter_metadata() == [
        {"reference_downscale_factor": "2"},
        {},
    ]
    assert pipeline.get_active_adapter_metadata("transformer_2") == []


def test_active_adapter_metadata_returns_copies():
    pipeline = _make_pipeline(_make_layer())
    pipeline.loaded_adapter_metadata = {"ic": {"reference_downscale_factor": "2"}}
    pipeline.cur_adapter_config = {"transformer": (["ic", "other"], [1.0, 0.5])}
    for entry in pipeline.get_active_adapter_metadata():
        entry.pop("reference_downscale_factor", None)
        entry["changed"] = "1"
    assert pipeline.loaded_adapter_metadata == {
        "ic": {"reference_downscale_factor": "2"}
    }
    assert pipeline.get_active_adapter_metadata() == [
        {"reference_downscale_factor": "2"},
        {},
    ]
