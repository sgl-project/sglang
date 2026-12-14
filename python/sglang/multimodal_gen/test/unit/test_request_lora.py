"""Request-level LoRA selection: request parsing, adapter registry and the
pipeline's switch between request adapters and the server's own state."""

import json
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.sample.lora import (
    LoRAAdapterRequest,
    normalize_request_lora,
    parse_lora_paths,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_request_lora_graph_key,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    wrap_with_lora_layer,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.lora.request_adapters import (
    RequestLoRARegistry,
)

_PIPELINE = "sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline"


def test_request_lora_accepts_vllm_omni_shapes():
    one = normalize_request_lora(
        {"lora_name": "style", "local_path": "/l/style.safetensors", "scale": 0.8}
    )
    assert one == (
        LoRAAdapterRequest(name="style", path="/l/style.safetensors", scale=0.8),
    )
    many = normalize_request_lora(
        json.dumps(
            [
                {"name": "a", "path": "/a", "int_id": 3},
                {"adapter": "b", "lora_scale": 2, "target": "transformer_2"},
            ]
        )
    )
    assert many == (
        LoRAAdapterRequest(name="a", path="/a"),
        LoRAAdapterRequest(name="b", scale=2.0, target="transformer_2"),
    )
    assert normalize_request_lora({"path": "org/repo"})[0].name == "org/repo"
    assert normalize_request_lora(many) == many
    assert normalize_request_lora(None) is None


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"scale": 1.0},
        {"name": "a", "color": "red"},
        {"name": "a", "scale": "high"},
        {"name": "a", "scale": float("inf")},
        {"name": "a", "target": "vae"},
        [{"name": "a"}, {"name": "a", "path": "/a"}],
        "not json",
    ],
)
def test_request_lora_rejects_malformed_entries(value):
    with pytest.raises(ValueError):
        normalize_request_lora(value)


def test_http_requests_cannot_name_lora_urls():
    from fastapi import HTTPException

    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        _validate_request_lora,
    )

    monolithic = SimpleNamespace(disagg_mode=False, stage_deployment=None)
    disaggregated = SimpleNamespace(disagg_mode=True, stage_deployment=None)
    _validate_request_lora({"name": "style", "path": "org/repo"}, monolithic)
    _validate_request_lora(None, disaggregated)
    for bad, server_args in (
        ({"path": "https://host/a.safetensors"}, monolithic),
        ({"scale": 1.0}, monolithic),
        ({"name": "style"}, disaggregated),
    ):
        with pytest.raises(HTTPException) as exc:
            _validate_request_lora(bad, server_args)
        assert exc.value.status_code == 400


def test_lora_paths_registry_syntax():
    assert parse_lora_paths(["style=/l/style.safetensors", "org/repo"]) == {
        "style": "/l/style.safetensors",
        "org/repo": "org/repo",
    }
    with pytest.raises(ValueError):
        parse_lora_paths(["a=/x", "a=/y"])


def test_request_lora_joins_the_batch_signature():
    plain = SamplingParams()
    styled = SamplingParams(lora={"name": "style", "path": "/s", "scale": 0.5})
    assert styled.lora == (LoRAAdapterRequest(name="style", path="/s", scale=0.5),)
    assert plain.lora is None
    field = next(f for f in plain.__dataclass_fields__.values() if f.name == "lora")
    assert not field.metadata.get("batch_sig_exclude", False)


def test_registry_resolves_known_adapters_only():
    registry = RequestLoRARegistry({"style": "/l/style"}, capacity=2)
    server = {"default": "/l/default"}

    def resolve(**kwargs):
        return registry.resolve(LoRAAdapterRequest(**kwargs), server)

    assert resolve(name="style") == ("style", "/l/style")
    assert resolve(name="default") == ("default", "/l/default")
    # a bare registered path selects the adapter registered under it
    assert resolve(name="/l/style", path="/l/style") == ("style", "/l/style")
    with pytest.raises(ValueError, match="Unknown LoRA adapter"):
        resolve(name="other")
    with pytest.raises(ValueError, match="already refers"):
        resolve(name="style", path="/elsewhere")
    with pytest.raises(ValueError, match="not registered"):
        resolve(name="new", path="/l/new")

    registry.allow_unregistered_paths = True
    assert resolve(name="new", path="/l/new") == ("new", "/l/new")
    registry.record_load("new", "/l/new")
    assert resolve(name="new") == ("new", "/l/new")


def test_registry_evicts_least_recently_used_request_adapters():
    registry = RequestLoRARegistry({}, capacity=3)
    for name in ("a", "b", "c"):
        registry.record_load(name, f"/{name}")
    registry.touch("a")
    loaded = ["server", "a", "b", "c"]
    # the server's own adapter is not tracked, so it is never a victim
    assert registry.evictions(loaded, ["d"]) == ["b", "c"]
    assert registry.evictions(loaded, ["a", "c"]) == ["b"]
    registry.pin(["b", "c"])
    with pytest.raises(ValueError, match="max-device-loras"):
        registry.evictions(loaded, ["a", "d"])


class _TestLoRAPipeline(LoRAPipeline):
    def create_pipeline_stages(self, server_args):
        return None


def _adapter(scale: float) -> dict[str, torch.Tensor]:
    return {
        "linear.lora_A": torch.full((1, 4), scale),
        "linear.lora_B": torch.full((4, 1), 0.5),
    }


def _make_pipeline(**registered) -> _TestLoRAPipeline:
    pipeline = object.__new__(_TestLoRAPipeline)
    pipeline._stages = []
    pipeline.modules = {"transformer": torch.nn.Module()}
    pipeline.server_args = SimpleNamespace(
        lora_alpha=None,
        lora_merge_mode="dynamic",
        model_path="/model",
        enable_torch_compile=False,
    )
    pipeline.lora_initialized = True
    pipeline.lora_adapters = defaultdict(dict)
    pipeline.loaded_adapter_paths = {}
    pipeline.loaded_adapter_files = {}
    pipeline.loaded_adapter_configs = {}
    pipeline.loaded_adapter_fingerprints = {}
    pipeline.loaded_adapter_alphas = {}
    pipeline.cur_adapter_name = {}
    pipeline.cur_adapter_path = {}
    pipeline.cur_adapter_strength = {}
    pipeline.cur_adapter_config = {}
    pipeline.lora_layers = {
        "linear": wrap_with_lora_layer(torch.nn.Linear(4, 4, bias=False))
    }
    pipeline.lora_layers_transformer_2 = {}
    pipeline.lora_layers_critic = {}
    pipeline.is_lora_merged = {}
    pipeline._request_registry = RequestLoRARegistry(
        registered, capacity=2, allow_unregistered_paths=True
    )
    pipeline._server_lora_state = []
    pipeline._temporarily_disable_offload = lambda **kwargs: nullcontext()

    def load(path, nickname, rank, weight_name=None, lora_alpha=None):
        if path.startswith("/missing"):
            raise FileNotFoundError(path)
        pipeline.lora_adapters[nickname] = _adapter(float(path.rsplit("/", 1)[1]))
        pipeline.loaded_adapter_paths[nickname] = path
        pipeline.loaded_adapter_alphas[nickname] = None

    pipeline.load_lora_adapter = load
    pipeline._fetch_request_lora = lambda path: None
    return pipeline


def _state(layer: BaseLayerWithLoRA):
    return (
        layer.disable_lora,
        None if layer.lora_A is None else layer.lora_A.data_ptr(),
        layer.strength,
        len(layer.lora_weights_list),
    )


@pytest.fixture(autouse=True)
def _single_rank():
    replica = SimpleNamespace(
        rank_in_group=0, broadcast_object=lambda obj, src: obj, barrier=lambda: None
    )
    with (
        patch(f"{_PIPELINE}.dist.get_rank", return_value=0),
        patch(f"{_PIPELINE}.get_replica_group", return_value=replica),
        patch(
            "sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token._request_lora_graph_key",
            None,
        ),
    ):
        yield


def test_request_adapter_matches_a_dedicated_dynamic_server():
    request = _make_pipeline()
    dedicated = _make_pipeline()
    dedicated.load_lora_adapter("/l/2", "style", 0)
    dedicated.set_lora("style", strength=0.75, merge_mode="dynamic")

    adapters = normalize_request_lora({"name": "style", "path": "/l/2", "scale": 0.75})
    request.apply_request_lora(adapters)

    x = torch.randn(3, 4)
    layer, reference = request.lora_layers["linear"], dedicated.lora_layers["linear"]
    reference.base_layer.weight.data.copy_(layer.base_layer.weight.data)
    assert torch.equal(layer(x), reference(x))
    assert get_request_lora_graph_key() == adapters


def test_restoring_the_server_state_reuses_its_tensors():
    pipeline = _make_pipeline()
    pipeline.load_lora_adapter("/l/1", "default", 0)
    pipeline.set_lora("default", strength=0.5, merge_mode="dynamic")
    layer = pipeline.lora_layers["linear"]
    server_state = _state(layer)

    pipeline.apply_request_lora(normalize_request_lora({"path": "/l/3"}))
    assert _state(layer) != server_state
    pipeline.apply_request_lora(None)
    assert _state(layer) == server_state
    assert get_request_lora_graph_key() is None
    assert pipeline.cur_adapter_config["transformer"] == (["default"], [0.5])


def test_request_adapters_on_a_server_without_lora_restore_the_base_path():
    pipeline = _make_pipeline()
    layer = pipeline.lora_layers["linear"]
    x = torch.randn(3, 4)
    base = layer(x)
    pipeline.apply_request_lora(normalize_request_lora({"path": "/l/4"}))
    assert not torch.equal(layer(x), base)
    pipeline.apply_request_lora(None)
    assert layer.disable_lora and layer.lora_A is None
    assert torch.equal(layer(x), base)


def test_restore_keeps_adapters_set_outside_the_request_path():
    """An adapter the admin switched off, or one a weight sync wrote onto the
    layers, is exactly as it was after a request adapter comes and goes."""
    pipeline = _make_pipeline()
    layer = pipeline.lora_layers["linear"]
    layer.set_lora_weights(
        torch.full((1, 4), 3.0), torch.full((4, 1), 0.5), merge_weights=False
    )
    layer.disable_lora = True
    fused_cache = object()
    layer._fused_lora_cache = fused_cache
    before = _state(layer)
    pipeline.apply_request_lora(normalize_request_lora({"path": "/l/2"}))
    assert not layer.disable_lora and layer._fused_lora_cache is None
    pipeline.apply_request_lora(None)
    assert _state(layer) == before
    assert layer._fused_lora_cache is fused_cache


def test_rejected_request_does_not_wrap_the_layers():
    pipeline = _make_pipeline()
    pipeline.lora_initialized = False
    with patch.object(_TestLoRAPipeline, "convert_to_lora_layers") as convert:
        with pytest.raises(ValueError, match="Unknown LoRA adapter"):
            pipeline.apply_request_lora(normalize_request_lora({"name": "nobody"}))
        with pytest.raises(ValueError, match="does not exist"):
            pipeline.apply_request_lora(
                normalize_request_lora({"path": "/l/1", "target": "transformer_2"})
            )
    convert.assert_not_called()


def test_graphs_are_captured_only_for_the_server_adapters():
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
        set_request_lora_graph_key,
    )
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
        DiffusionBreakableCudaGraphRunner,
    )

    runner = object.__new__(DiffusionBreakableCudaGraphRunner)
    runner._disabled_reason = None
    runner._blocked = set()
    runner.entries = {}
    set_request_lora_graph_key(normalize_request_lora({"name": "a"}))
    try:
        with patch.object(DiffusionBreakableCudaGraphRunner, "_capture") as capture:
            assert runner.capture(hidden_states=torch.zeros(2)) is False
        capture.assert_not_called()
    finally:
        set_request_lora_graph_key(None)


def test_rejected_request_leaves_the_layers_untouched():
    pipeline = _make_pipeline()
    pipeline.apply_request_lora(normalize_request_lora({"path": "/l/1"}))
    layer = pipeline.lora_layers["linear"]
    before = _state(layer)
    with pytest.raises(FileNotFoundError):
        pipeline.apply_request_lora(normalize_request_lora({"path": "/missing/1"}))
    with pytest.raises(ValueError, match="Unknown LoRA adapter"):
        pipeline.apply_request_lora(normalize_request_lora({"name": "nobody"}))
    assert _state(layer) == before


def test_request_adapters_evict_only_request_loaded_ones():
    pipeline = _make_pipeline()
    pipeline.load_lora_adapter("/l/1", "default", 0)
    pipeline.set_lora("default", merge_mode="dynamic")
    for path in ("/l/2", "/l/3"):
        pipeline.apply_request_lora(normalize_request_lora({"path": path}))
    assert set(pipeline.loaded_adapter_paths) == {"default", "/l/3"}
    assert pipeline.request_lora_status()["request_adapters"] == ["/l/3"]


def test_active_adapter_metadata_follows_request_adapters():
    """While a request's adapters are applied, the active adapter metadata is
    theirs, not the server's; an evicted adapter's metadata goes with it."""
    pipeline = _make_pipeline()
    load = pipeline.load_lora_adapter

    def load_with_metadata(path, nickname, rank, **kwargs):
        load(path, nickname, rank, **kwargs)
        pipeline.loaded_adapter_metadata = {
            **pipeline.loaded_adapter_metadata,
            nickname: {"reference_downscale_factor": path.rsplit("/", 1)[1]},
        }

    pipeline.load_lora_adapter = load_with_metadata
    pipeline.load_lora_adapter("/l/1", "default", 0)
    pipeline.set_lora("default", merge_mode="dynamic")

    pipeline.apply_request_lora(normalize_request_lora({"path": "/l/2"}))
    assert pipeline.get_active_adapter_metadata() == [
        {"reference_downscale_factor": "2"}
    ]
    pipeline.apply_request_lora(None)
    assert pipeline.get_active_adapter_metadata() == [
        {"reference_downscale_factor": "1"}
    ]
    pipeline.apply_request_lora(normalize_request_lora({"path": "/l/3"}))
    assert set(pipeline.loaded_adapter_metadata) == {"default", "/l/3"}


def test_request_lora_refuses_a_merged_server_adapter():
    pipeline = _make_pipeline()
    pipeline.load_lora_adapter("/l/1", "default", 0)
    pipeline.set_lora("default", merge_mode="merge")
    with pytest.raises(ValueError, match="merged"):
        pipeline.apply_request_lora(normalize_request_lora({"path": "/l/2"}))


def test_torch_compile_refuses_request_lora():
    pipeline = _make_pipeline()
    pipeline.server_args.enable_torch_compile = True
    with pytest.raises(ValueError, match="enable-torch-compile"):
        pipeline.apply_request_lora(normalize_request_lora({"path": "/l/1"}))
    assert pipeline.lora_layers["linear"].disable_lora


def test_dits_whose_base_path_changes_when_wrapped_refuse_lazy_wrapping():
    from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT

    class _FusedQuantDiT(BaseDiT):
        _fsdp_shard_conditions = []
        param_names_mapping = {}
        _compile_conditions = []

        def forward(self, *args, **kwargs):
            raise NotImplementedError

        def lora_wrapping_changes_base_path(self):
            return True

    pipeline = _make_pipeline()
    pipeline.lora_initialized = False
    pipeline.modules["transformer"] = object.__new__(_FusedQuantDiT)
    with patch.object(_TestLoRAPipeline, "convert_to_lora_layers") as convert:
        with pytest.raises(ValueError, match="--lora-path"):
            pipeline.apply_request_lora(normalize_request_lora({"path": "/l/1"}))
    convert.assert_not_called()


def test_pipelines_with_stage_adapters_refuse_request_lora():
    pipeline = _make_pipeline()
    with patch.object(_TestLoRAPipeline, "supports_request_lora", False):
        with pytest.raises(ValueError, match="does not accept"):
            pipeline.apply_request_lora(normalize_request_lora({"path": "/l/1"}))


def test_worker_refuses_mixed_adapter_batches():
    worker = GPUWorker.__new__(GPUWorker)
    worker.pipeline = _make_pipeline()
    reqs = [
        SimpleNamespace(sampling_params=SamplingParams(lora={"path": "/l/1"})),
        SimpleNamespace(sampling_params=SamplingParams()),
    ]
    with pytest.raises(ValueError, match="different LoRA adapters"):
        worker._mount_request_lora(reqs)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
