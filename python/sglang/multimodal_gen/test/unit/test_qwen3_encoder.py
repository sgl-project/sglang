from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

import sglang.multimodal_gen.runtime.models.encoders.qwen3 as qwen3
import sglang.srt.layers.activation as srt_activation
from sglang.multimodal_gen.configs.models.encoders.qwen3 import (
    Qwen3TextArchConfig,
    Qwen3TextConfig,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen3 import Qwen3ForCausalLM
from sglang.multimodal_gen.runtime.post_training.weights_updater import WeightsUpdater
from sglang.srt.layers.activation import SiluAndMul


def _refit_encoder():
    arch = Qwen3TextArchConfig(
        vocab_size=64,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        max_position_embeddings=16,
    )
    arch.rope_parameters = {"rope_type": "default", "rope_theta": 1e6}
    return Qwen3ForCausalLM(Qwen3TextConfig(arch_config=arch))


def _write_checkpoint(root, weights):
    directory = root / "text_encoder"
    directory.mkdir(parents=True)
    path = directory / "weights.safetensors"
    save_file(weights, path)
    return path


@pytest.fixture
def disk_refit(tmp_path, single_process_model_parallel):
    model = _refit_encoder()

    def weights(seed):
        gen = torch.Generator().manual_seed(seed)
        state = {
            f"model.{name}": torch.randn(param.shape, generator=gen)
            for name, param in model.named_parameters()
        }
        qkv = state.pop("model.layers.0.self_attn.qkv_proj.weight")
        attn = model.layers[0].self_attn
        shards = qkv.split([attn.q_size, attn.kv_size, attn.kv_size])
        for part, shard in zip("qkv", shards):
            state[f"model.layers.0.self_attn.{part}_proj.weight"] = shard
        gate, up = state.pop("model.layers.0.mlp.gate_up_proj.weight").chunk(2)
        state["model.layers.0.mlp.gate_proj.weight"] = gate
        state["model.layers.0.mlp.up_proj.weight"] = up
        return state

    a, b = tmp_path / "a", tmp_path / "b"
    _write_checkpoint(a, weights(1))
    _write_checkpoint(b, weights(2))
    modules = {"text_encoder": model}
    updater = WeightsUpdater(
        SimpleNamespace(modules=modules, get_module=modules.get, model_path=str(a))
    )
    return model, updater, a, b


def _assert_matches_cold(model, checkpoint):
    cold = _refit_encoder()
    cold.load_weights(
        load_file(checkpoint / "text_encoder/weights.safetensors").items()
    )
    for name, param in cold.named_parameters():
        assert torch.equal(model.get_parameter(name), param), name


def test_disk_refit_matches_qwen3_cold_load(disk_refit, tmp_path):
    """Disk updates must reproduce cold loads for split and packed QKV."""
    model, updater, a, b = disk_refit
    for checkpoint in (a, b, a):
        success, message = updater.update_weights_from_disk(
            str(checkpoint), target_modules=["text_encoder"]
        )
        assert success, message
        _assert_matches_cold(model, checkpoint)

    # Existing checkpoints can already use the fused in-memory parameter names.
    packed = tmp_path / "packed"
    _write_checkpoint(
        packed, {name: value + 1 for name, value in model.state_dict().items()}
    )
    success, message = updater.update_weights_from_disk(
        str(packed), target_modules=["text_encoder"]
    )
    assert success, message
    _assert_matches_cold(model, packed)


@pytest.mark.parametrize(
    "failure",
    [
        "missing_parameter",
        "missing_shard",
        "missing_gate",
        "wrong_shape",
        "corrupt_file",
    ],
)
def test_failed_qwen3_disk_refit_restores_last_checkpoint(
    disk_refit, tmp_path, failure
):
    """Rejected updates must leave all parameters at their last good values."""
    model, updater, _, b = disk_refit
    success, message = updater.update_weights_from_disk(
        str(b), target_modules=["text_encoder"]
    )
    assert success, message
    bad = tmp_path / "bad"
    weights = {
        name: torch.zeros_like(t)
        for name, t in load_file(b / "text_encoder/weights.safetensors").items()
    }
    if failure == "missing_parameter":
        del weights["model.norm.weight"]
    elif failure == "missing_shard":
        del weights["model.layers.0.self_attn.k_proj.weight"]
    elif failure == "missing_gate":
        del weights["model.layers.0.mlp.gate_proj.weight"]
    elif failure == "wrong_shape":
        weights["model.norm.weight"] = torch.zeros(3)
    path = _write_checkpoint(bad, weights)
    if failure == "corrupt_file":
        path.write_bytes(b"invalid safetensors")
    success, message = updater.update_weights_from_disk(
        str(bad), target_modules=["text_encoder"]
    )
    assert not success
    assert "text_encoder" in message
    _assert_matches_cold(model, b)


class _CaptureLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.position_ids = None
        self.attention_lengths = None

    def forward(self, position_ids, hidden_states, residual, attention_lengths):
        self.position_ids = position_ids
        self.attention_lengths = attention_lengths
        if residual is None:
            residual = torch.zeros_like(hidden_states)
        return hidden_states, residual


class _IdentityNorm(torch.nn.Module):
    def forward(self, hidden_states, residual):
        if residual is not None:
            hidden_states = hidden_states + residual
        return hidden_states, None


def test_mlp_reuses_srt_activation_without_server_context(monkeypatch):
    def fail_get_exec():
        raise AssertionError("SiluAndMul must not read an unpublished context")

    monkeypatch.setattr(srt_activation, "publish_role", lambda: None)
    monkeypatch.setattr(srt_activation, "get_exec", fail_get_exec)

    def make_linear(*_args, **_kwargs):
        return torch.nn.Identity()

    monkeypatch.setattr(qwen3, "MergedColumnParallelLinear", make_linear)
    monkeypatch.setattr(qwen3, "RowParallelLinear", make_linear)

    mlp = qwen3.Qwen3MLP(16, 24, "silu")

    assert isinstance(mlp.act_fn, SiluAndMul)


def test_default_position_ids_batch_shape():
    model = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
    torch.nn.Module.__init__(model)
    layer = _CaptureLayer()
    model.config = SimpleNamespace(output_hidden_states=False)
    model.layers = torch.nn.ModuleList([layer])
    model.norm = _IdentityNorm()

    def get_input_embeddings(input_ids):
        return torch.zeros(input_ids.shape[0], input_ids.shape[1], 8)

    model.get_input_embeddings = get_input_embeddings

    input_ids = torch.zeros(2, 4, dtype=torch.long)
    attention_mask = torch.ones(2, 4, dtype=torch.long)

    model(input_ids=input_ids, attention_mask=attention_mask)

    assert layer.position_ids.shape == input_ids.shape
    assert torch.equal(layer.position_ids[0], torch.arange(4))
    assert torch.equal(layer.position_ids[1], torch.arange(4))
    assert layer.attention_lengths == (4, 4)


def test_fp8_qkv_scale_uses_the_packed_parameter_loader():
    model = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
    torch.nn.Module.__init__(model)
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = torch.nn.Module()
    scale = torch.nn.Parameter(torch.zeros(3, 1), requires_grad=False)

    def load_scale(param, loaded_scale, shard_id):
        param.data[{"q": 0, "k": 1, "v": 2}[shard_id]].copy_(loaded_scale)

    scale.weight_loader = load_scale
    layer.self_attn.qkv_proj.register_parameter("weight_scale_inv", scale)
    model.layers = torch.nn.ModuleList([layer])
    model.config = SimpleNamespace(
        arch_config=SimpleNamespace(
            stacked_params_mapping=[(".qkv_proj", ".q_proj", "q")]
        )
    )

    loaded = model.load_weights(
        [("model.layers.0.self_attn.q_proj.weight_scale_inv", torch.tensor([2.0]))]
    )

    assert loaded == {"layers.0.self_attn.qkv_proj.weight_scale_inv"}
    torch.testing.assert_close(scale[:, 0], torch.tensor([2.0, 0.0, 0.0]))
