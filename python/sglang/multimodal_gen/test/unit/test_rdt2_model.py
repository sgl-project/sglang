# SPDX-License-Identifier: Apache-2.0
import copy
import json

import pytest
import torch
from torch import nn

from sglang.multimodal_gen.runtime.models.vlas.rdt2_core import (
    ExpertConfig,
    KVOnlyDecoderLayer,
    RDT2ActionExpert,
)
from sglang.multimodal_gen.runtime.models.vlas.rdt2_policy import (
    RDT2Policy,
    _load_expert,
    _release_backbone_name,
    backbone_shards,
)

TINY = ExpertConfig(
    hidden_size=16,
    depth=2,
    num_heads=2,
    num_kv_heads=1,
    num_register_tokens=2,
    norm_eps=1e-5,
    ffn_hidden_size=32,
    action_dim=3,
    state_dim=4,
    horizon=5,
)


def tiny_expert(dtype=torch.float32, seed=0):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        expert = RDT2ActionExpert(TINY)
        with torch.no_grad():
            for parameter in expert.parameters():
                parameter.normal_(std=0.3)
    return expert.to(dtype).eval()


def backbone_kv(length=7, batch=1, device="cpu", dtype=torch.float32, seed=1):
    generator = torch.Generator().manual_seed(seed)
    kv = [
        tuple(
            torch.randn(batch, 1, length, 8, generator=generator).to(device, dtype)
            for _ in range(2)
        )
        for _ in range(TINY.depth)
    ]
    return kv, torch.ones(batch, length, dtype=torch.bool, device=device)


def test_release_hidden_sizes():
    from sglang.multimodal_gen.test.unit.test_rdt2_config import RELEASE_EXPERT

    config = ExpertConfig.from_release(RELEASE_EXPERT)
    # FeedForward(4 * 1024) of the release rounds 2/3 of it up to 256: 2816.
    assert config.ffn_hidden_size == 2816
    assert (config.num_heads, config.num_kv_heads, config.horizon) == (8, 4, 24)


def test_expert_loads_release_weights_strictly(tmp_path):
    expert = tiny_expert()
    state = dict(expert.state_dict())
    # The release also ships its text-condition branch, unused with backbone K/V.
    for block in range(TINY.depth):
        for name in RDT2ActionExpert.UNUSED_WEIGHTS:
            state[f"model.blocks.{block}.{name}"] = torch.zeros(1)
    path = tmp_path / "pytorch_model.bin"
    torch.save(state, path)
    resident = RDT2ActionExpert(TINY)
    _load_expert(resident, tmp_path, torch.bfloat16)
    for name, tensor in resident.state_dict().items():
        assert tensor.dtype == torch.bfloat16
        torch.testing.assert_close(tensor, state[name].bfloat16())
    for broken in ({"model.final_layer.ffn.fc2.bias": None}, {"model.extra": 1}):
        changed = dict(state)
        for name, value in broken.items():
            if value is None:
                del changed[name]
            else:
                changed[name] = torch.zeros(value)
        torch.save(changed, path)
        with pytest.raises(ValueError, match="Incompatible RDT2 expert weights"):
            _load_expert(RDT2ActionExpert(TINY), tmp_path, torch.float32)


def test_expert_prefers_safetensors_like_the_release_hub_mixin(tmp_path):
    from safetensors.torch import save_file

    expert = tiny_expert(seed=1)
    save_file(dict(expert.state_dict()), tmp_path / "model.safetensors")
    # A stale .bin beside it must not win.
    torch.save(dict(tiny_expert(seed=2).state_dict()), tmp_path / "pytorch_model.bin")
    resident = RDT2ActionExpert(TINY)
    _load_expert(resident, tmp_path, torch.float32)
    torch.testing.assert_close(resident.state_dict(), expert.state_dict())


def test_backbone_download_skips_shards_without_used_tensors(tmp_path):
    index = {
        "weight_map": {
            "visual.patch_embed.proj.weight": "a.safetensors",
            "model.embed_tokens.weight": "a.safetensors",
            "model.layers.1.self_attn.k_proj.weight": "b.safetensors",
            # The deepest cross-attended layer contributes only its K/V.
            "model.layers.1.mlp.up_proj.weight": "c.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "c.safetensors",
            "model.layers.2.self_attn.k_proj.weight": "d.safetensors",
            "lm_head.weight": "d.safetensors",
        }
    }
    (tmp_path / "index.json").write_text(json.dumps(index))
    assert backbone_shards(tmp_path / "index.json", 2) == [
        "a.safetensors",
        "b.safetensors",
    ]


def test_self_attention_reads_interleaved_release_kv_projection():
    attn = tiny_expert().model.blocks[0].attn
    x = torch.randn(1, 3, 16)
    with torch.no_grad():
        # Zero the even (key) features of the release's [..., head_dim, 2] layout.
        attn.wkv.weight.view(1, 8, 2, 16)[:, :, 0] = 0
        values = attn.wkv(x).view(1, 3, 1, 8, 2)[..., 1]
        # Uniform attention averages the values over the sequence.
        expected = attn.wo(
            values.mean(1, keepdim=True).expand(1, 3, 2, 8).reshape(1, 3, 16)
        )
        torch.testing.assert_close(attn(x), expected)


def test_cross_attention_ignores_masked_backbone_tokens():
    expert = tiny_expert()
    kv, mask = backbone_kv()
    mask[:, :3] = False
    noise = torch.randn(1, 5, 3)
    state = torch.randn(1, 4)
    with torch.no_grad():
        out = expert.sample(state, noise, kv, mask, num_steps=2)
        for keys, values in kv:
            keys[:, :, :3] = 1e3
            values[:, :, :3] = -1e3
        torch.testing.assert_close(expert.sample(state, noise, kv, mask, 2), out)


def test_sampler_accumulates_time_in_model_dtype():
    expert = tiny_expert(torch.bfloat16)
    seen = []
    expert.model.register_forward_hook(
        lambda module, args, output: seen.append(args[1].item())
    )
    kv, mask = backbone_kv(dtype=torch.bfloat16)
    noise = torch.randn(1, 5, 3, dtype=torch.bfloat16)
    with torch.no_grad():
        out = expert.sample(torch.zeros(1, 4), noise, kv, mask, num_steps=5)
    # models/rdt_runner.py adds 0.2 to a BF16 tensor; t is not linspace(0, 1).
    assert seen == [0.0, 0.2001953125, 0.400390625, 0.6015625, 0.80078125]
    assert out.dtype == torch.bfloat16


def test_newer_transformers_backbone_names_map_to_the_release_layout():
    assert (
        _release_backbone_name("model.language_model.layers.3.mlp.up_proj.weight")
        == "model.layers.3.mlp.up_proj.weight"
    )
    assert (
        _release_backbone_name("model.visual.blocks.0.attn.qkv.weight")
        == "visual.blocks.0.attn.qkv.weight"
    )
    assert (
        _release_backbone_name("visual.merger.mlp.0.bias") == "visual.merger.mlp.0.bias"
    )


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="SRT rotary and CUDA graphs need CUDA"
)


@pytest.fixture
def cuda_server_args(tmp_path):
    from sglang.multimodal_gen.configs.pipeline_configs import RDT2PipelineConfig
    from sglang.multimodal_gen.runtime.server_args import (
        ServerArgs,
        set_global_server_args,
    )
    from sglang.multimodal_gen.test.unit.test_rdt2_config import RELEASE_EXPERT

    (tmp_path / "config.json").write_text(json.dumps(RELEASE_EXPERT))
    set_global_server_args(
        ServerArgs(
            model_path=str(tmp_path),
            num_gpus=1,
            pipeline_config=RDT2PipelineConfig(),
            attention_backend="torch_sdpa",
        )
    )


@requires_cuda
def test_kv_only_layer_caches_the_full_layer_keys_and_values(cuda_server_args):
    from transformers import DynamicCache, Qwen2_5_VLTextConfig

    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import (
        Qwen2_5_VLDecoderLayer,
    )

    config = Qwen2_5_VLTextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
    )
    config._attn_implementation = "sdpa"
    with torch.device("cuda"):
        torch.manual_seed(0)
        layer = Qwen2_5_VLDecoderLayer(config, 0)
        for parameter in layer.parameters():
            nn.init.normal_(parameter, std=0.1)
        kv_only = KVOnlyDecoderLayer(copy.deepcopy(layer))
        hidden = torch.randn(2, 5, 32)
        positions = torch.randint(0, 10, (3, 2, 5))
    assert {name.split(".")[0] for name, _ in kv_only.named_parameters()} == {
        "input_layernorm",
        "self_attn",
    }
    caches = []
    for module in (layer, kv_only):
        cache = DynamicCache(config=config)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            module(
                hidden,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.arange(5, device="cuda"),
            )
        caches.append(cache.layers[0])
    assert torch.equal(caches[0].keys, caches[1].keys)
    assert torch.equal(caches[0].values, caches[1].values)


@requires_cuda
def test_cuda_graph_replays_follow_new_observations():
    from sglang.multimodal_gen.runtime.vla.cuda_graph import VLATensorGraphRunner

    policy = RDT2Policy.__new__(RDT2Policy)
    nn.Module.__init__(policy)
    policy.expert = tiny_expert().cuda()
    policy.action_graph = VLATensorGraphRunner("test", enabled=True, max_entries=2)
    policy.graph_num_steps = 3
    outputs = []
    for seed in (1, 2, 1):
        kv, mask = backbone_kv(device="cuda", seed=seed)
        policy.encode_prefix = lambda observation, kv=kv, mask=mask: (kv, mask)
        observation = {"state": torch.full((1, 4), float(seed))}
        noise = torch.randn(1, 5, 3, device="cuda", generator=None)
        graphed = policy.predict(observation, noise, num_steps=3)
        eager = policy.predict(observation, noise, num_steps=3, enable_cuda_graph=False)
        torch.testing.assert_close(graphed, eager, rtol=0, atol=0)
        outputs.append(graphed)
    assert policy.action_graph.cache_info().captures == 1
    assert not torch.equal(outputs[0], outputs[1])
    # Another step count unrolls a different loop and must not be captured.
    policy.predict(observation, noise, num_steps=4)
    assert policy.action_graph.cache_info().captures == 1
