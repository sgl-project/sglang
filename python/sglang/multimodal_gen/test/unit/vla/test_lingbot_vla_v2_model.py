# SPDX-License-Identifier: Apache-2.0
import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import constants as hub_constants
from safetensors.torch import save_file
from torch import nn
from transformers import Qwen3VLConfig

from sglang.kernels import PlatformInfo, select_kernel
from sglang.multimodal_gen.runtime.loader.utils import initialize_model
from sglang.multimodal_gen.runtime.models.vlas import (
    LingbotVlaV2Policy,
    lingbot_vla_v2_policy,
)
from sglang.multimodal_gen.runtime.models.vlas.lingbot_vla_v2_core import (
    ExpertConfig,
    RoutedMLP,
)
from sglang.multimodal_gen.runtime.models.vlas.lingbot_vla_v2_policy import (
    _load_weights,
    _raw_name,
    _release_path,
)
from sglang.multimodal_gen.runtime.pipelines import lingbot_vla_v2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Flash SDPA")
def test_sdpa_fallback_isolates_camera_views(tiny_policy, monkeypatch):
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    attn = tiny_policy.prefix_model.qwen.visual.blocks[0].attn.cuda().eval()
    n, d = 16, attn.qkv.in_features
    frames = torch.randn(3 * n, d, device="cuda", dtype=attn.qkv.weight.dtype)
    positions = torch.randn(3 * n, d // attn.num_heads, device="cuda")
    rope = positions.cos(), positions.sin()
    boundaries = torch.arange(4, dtype=torch.int32, device="cuda") * n
    with torch.inference_mode():
        before = attn(frames, boundaries, rope, n)
        frames[n : 2 * n].neg_()
        after = attn(frames, boundaries, rope, n)
    assert torch.equal(before[:n], after[:n])
    assert torch.equal(before[2 * n :], after[2 * n :])
    assert not torch.equal(before[n : 2 * n], after[n : 2 * n])


@pytest.fixture
def observation():
    return {
        "images": torch.arange(96, dtype=torch.float32).reshape(1, 1, 4, 24),
        "image_grid_thw": torch.tensor([[[1, 2, 2]]]),
        "img_masks": torch.tensor([[True]]),
        "state": torch.zeros(1, 4),
        "lang_tokens": torch.tensor([[8, 9, 0]]),
        "lang_masks": torch.tensor([[True, True, False]]),
    }


@pytest.fixture(scope="module")
def reference_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("lingbot-policy")
    text = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "pad_token_id": 0,
        "eos_token_id": 3,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 1, 2],
        },
    }
    vision = {
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_heads": 4,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 32,
        "deepstack_visual_indexes": [0],
        "num_position_embeddings": 16,
    }
    qwen = Qwen3VLConfig(
        text_config=text,
        vision_config=vision,
        vision_start_token_id=4,
        vision_end_token_id=5,
        image_token_id=6,
        video_token_id=7,
    )
    qwen._attn_implementation = "eager"
    expert = ExpertConfig(
        width=16,
        action_dim=4,
        experts=3,
        top_k=2,
        expert_size=12,
        shared_size=8,
        query_tokens=2,
        align_tokens=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        policy = LingbotVlaV2Policy(qwen, expert, "cpu")
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.normal_(std=0.08)
    parameters = {_raw_name(k): v.contiguous() for k, v in policy.state_dict().items()}
    parameters["model.depth_align_head.test_only"] = torch.ones(1)
    index = {}
    for part in range(2):
        shard = f"part-{part}.safetensors"
        group = list(parameters)[part::2]
        save_file({k: parameters[k] for k in group}, root / shard)
        index.update(dict.fromkeys(group, shard))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    return root, policy, {"qwen_config": qwen, "expert": expert, "device": "cpu"}


@pytest.fixture(params=[torch.float32, torch.bfloat16])
def tiny_policy(reference_checkpoint, request):
    root, _, config = reference_checkpoint
    resident = initialize_model(
        LingbotVlaV2Policy,
        config,
        request.param,
        torch.device("cpu"),
    )
    _load_weights(resident, root, dtype=request.param, device="cpu")
    assert {p.dtype for p in resident.parameters()} == {request.param}
    return resident.eval()


def test_loads_original_shards_at_release_precision(reference_checkpoint, tiny_policy):
    _, policy, config = reference_checkpoint
    assert all(
        layer.mlp.expert_config is config["expert"]
        for layer in tiny_policy.action_model.layers
    )
    dtype = next(tiny_policy.parameters()).dtype
    # The official strict CPU load copies raw FP32 into the Qwen modules' BF16
    # parameters, including when the final model runs in FP32.
    for name, checkpoint_dtype in (
        ("prefix_model.qwen.language_model.embed_tokens.weight", torch.bfloat16),
        ("action_model.layers.0.self_attn.q_proj.bias", torch.bfloat16),
        ("action_model.norm.weight", torch.bfloat16),
        ("prefix_model.qwen.visual.patch_embed.proj.weight", torch.float32),
        ("action_model.layers.0.mlp.experts.up_proj", torch.float32),
        ("action_model.layers.0.input_layernorm.gamma.weight", torch.float32),
    ):
        expected = policy.get_parameter(name).to(checkpoint_dtype).to(dtype)
        torch.testing.assert_close(
            tiny_policy.get_parameter(name), expected, atol=0, rtol=0
        )
    for name, buffer in tiny_policy.named_buffers():
        if "inv_freq" in name:
            expected = policy.get_buffer(name).to(dtype)
            torch.testing.assert_close(buffer, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "bad_input, error",
    [
        ("missing", "missing"),
        ("extra", "unexpected"),
        ("unindexed", "weight index"),
        ("shape", "size mismatch"),
        ("dtype", "float32|FP32"),
        ("missing_file", "part-1"),
    ],
)
def test_rejects_incomplete_and_incompatible_shards(tmp_path, bad_input, error):
    model = nn.Module()
    model.action_model = nn.Module()
    model.action_model.proj = nn.Linear(2, 2, bias=False, device="meta")
    shard = tmp_path / "part-1.safetensors"
    index = {"model.proj.weight": shard.name}
    save_file({"model.proj.weight": torch.eye(2)}, shard)
    if bad_input == "missing":
        del index["model.proj.weight"]
    elif bad_input == "extra":
        index["model.unknown.weight"] = shard.name
    elif bad_input == "unindexed":
        save_file({"model.proj.weight": torch.eye(2), "unlisted": torch.ones(1)}, shard)
    elif bad_input == "shape":
        save_file({"model.proj.weight": torch.ones(3, 2)}, shard)
    elif bad_input == "dtype":
        save_file({"model.proj.weight": torch.eye(2, dtype=torch.bfloat16)}, shard)
    else:
        shard.unlink()
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError), match=error):
        _load_weights(model, tmp_path)


@pytest.mark.parametrize("robotwin", [False, True])
@pytest.mark.parametrize(
    ("arch", "action_entries"),
    [
        (None, 8),
        ((7, 5), 8),
        ((8, 0), 8),
        ((8, 9), 8),
        ((9, 0), 0),
        ((9, 0), 3),
        ((10, 0), 8),
        ((12, 0), 8),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_loader_selects_cuda_experts_and_graph(
    tmp_path, monkeypatch, arch, robotwin, dtype, action_entries
):
    # An empty module exercises the CUDA loader settings on CPU-only machines.
    model = nn.Module()
    model.prefix_model = nn.Module()
    model.prefix_model.context_graph = None
    model.action_graph = None
    if robotwin:
        monkeypatch.setattr(
            lingbot_vla_v2_policy, "_release_path", lambda *_: (tmp_path, tmp_path)
        )
        monkeypatch.setattr(
            lingbot_vla_v2_policy, "_expert_config", lambda _: ExpertConfig()
        )

    def initialize(cls, kwargs, dtype, device):
        expert = kwargs["expert"]
        assert expert.release_cuda_experts == (arch is not None and arch >= (8, 0))
        assert expert.release_cuda_norm == (arch is not None and not robotwin)
        assert expert.is_robotwin == robotwin
        if arch is not None:
            assert select_kernel("diffusion.lingbot_vla_rmsnorm").is_available(
                PlatformInfo("cuda", *arch)
            )
        return model

    monkeypatch.setattr(lingbot_vla_v2_policy, "initialize_model", initialize)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: arch)
    monkeypatch.setattr(lingbot_vla_v2_policy, "QWEN3_VL_MODEL_ID", str(tmp_path))
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_vl"}')
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    previous = cudnn.allow_tf32, matmul.allow_tf32
    try:
        cudnn.allow_tf32 = matmul.allow_tf32 = True
        lingbot_vla_v2_policy.LingbotVlaV2Policy.from_pretrained(
            str(tmp_path),
            revision=None,
            device="cuda" if arch is not None else "cpu",
            inputs_normalized=not robotwin,
            dtype=dtype,
            enable_action_cuda_graph=True,
            action_cuda_graph_max_entries=action_entries,
        )
        if arch is not None and (robotwin or arch >= (8, 0)) and action_entries:
            assert model.action_graph.cache_info().max_entries == action_entries
        else:
            assert model.action_graph is None
        if arch is not None and dtype == torch.bfloat16:
            assert model.prefix_model.context_graph.cache_info().max_entries == 2
        else:
            assert model.prefix_model.context_graph is None
        assert cudnn.allow_tf32
        assert matmul.allow_tf32
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = previous


@pytest.mark.parametrize(
    ("option", "dtype"), [("bf16", torch.bfloat16), ("fp32", torch.float32)]
)
def test_pipeline_loads_entire_policy_in_requested_precision(
    monkeypatch, option, dtype
):
    target = torch.device("cuda:0")
    load = Mock()
    monkeypatch.setattr(lingbot_vla_v2, "get_local_torch_device", lambda: target)
    monkeypatch.setattr(LingbotVlaV2Policy, "from_pretrained", load)
    pipeline = object.__new__(lingbot_vla_v2.LingBotVLA2Pipeline)
    pipeline.model_path = "robbyant/lingbot-vla-v2-6b"
    config = SimpleNamespace(
        inputs_normalized=True,
        dit_precision=option,
        enable_action_cuda_graph=False,
        prefix_cuda_graph_max_entries=3,
        action_cuda_graph_max_entries=5,
    )
    args = SimpleNamespace(pipeline_config=config, revision="release")
    assert pipeline.load_modules(args) == {"policy": load.return_value}
    load.assert_called_once_with(
        pipeline.model_path,
        device=target,
        revision="release",
        inputs_normalized=True,
        dtype=dtype,
        enable_action_cuda_graph=False,
        prefix_cuda_graph_max_entries=3,
        action_cuda_graph_max_entries=5,
    )


def test_fixed_noise_and_seed_run_full_policy(tiny_policy, observation):
    inputs = {
        "observation": observation,
        "num_steps": 2,
        "seed": 29,
    }
    noise = torch.arange(200).view(50, 4) * 0.001
    original = noise.clone()
    actions = tiny_policy.predict(**inputs, noise=noise)
    assert actions.shape == (50, 4)
    assert actions.dtype == tiny_policy.action_model.state_proj.weight.dtype
    assert actions.isfinite().all()
    assert not torch.equal(actions, noise)
    torch.testing.assert_close(noise, original)
    torch.testing.assert_close(
        actions, tiny_policy.predict(**dict(inputs, seed=30), noise=noise.tolist())
    )
    with pytest.raises(ValueError, match="noise"):
        tiny_policy.predict(**inputs, noise=torch.ones(50, 2))
    with pytest.raises(ValueError, match="finite"):
        tiny_policy.predict(**inputs, noise=torch.full_like(noise, float("nan")))
    global_state = torch.random.get_rng_state()
    first = tiny_policy.predict(**inputs, noise=None)
    torch.testing.assert_close(first, tiny_policy.predict(**inputs, noise=None))
    assert torch.equal(torch.random.get_rng_state(), global_state)


@pytest.mark.parametrize("size", [2, 4])
def test_grouped_actions_match_individual(tiny_policy, observation, size):
    samples, noises, seeds = [], [], list(range(size))
    for i in seeds:
        obs = {k: v.clone() for k, v in observation.items()}
        for key in ("images", "image_grid_thw", "img_masks"):
            obs[key] = torch.cat((obs[key], obs[key]), dim=1)
        obs["images"] += i
        obs["img_masks"][0, 1] = i % 2 == 0
        obs["lang_masks"][0, 2] = i % 2 != 0
        obs["state"] += i
        samples.append(obs)
        noises.append(torch.full((50, 4), 0.1 * i) if i % 2 else None)
    expected = torch.stack(
        [
            tiny_policy.predict(obs, noise=noise, seed=seed, num_steps=2)
            for obs, noise, seed in zip(samples, noises, seeds, strict=True)
        ]
    )
    actual = tiny_policy.predict_grouped(samples, noises, seeds, num_steps=2)
    torch.testing.assert_close(actual, expected)


def test_image_pad_in_prompt_is_a_language_token(tiny_policy, observation):
    qwen = tiny_policy.prefix_model.qwen
    image_pad = qwen.config.image_token_id
    token = observation["lang_tokens"][0, 0].item()
    with torch.no_grad():
        embeddings = qwen.language_model.embed_tokens.weight
        embeddings[image_pad].copy_(embeddings[token])
    expected = tiny_policy.predict(observation, noise=None, seed=17, num_steps=1)
    observation["lang_tokens"][0, 0] = image_pad
    actual = tiny_policy.predict(observation, noise=None, seed=17, num_steps=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("robotwin", [False, True])
def test_moe_correction_selects_experts_without_changing_weights(robotwin, monkeypatch):
    block = RoutedMLP(
        ExpertConfig(
            width=3,
            experts=4,
            top_k=2,
            expert_size=4,
            shared_size=3,
            is_robotwin=robotwin,
        )
    )
    rng = torch.Generator().manual_seed(44)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.normal_(generator=rng)
        block.e_score_correction_bias.copy_(torch.tensor([2.0, -3.0, 0.0, 1.0]))
    x = torch.randn(1, 5, 3, generator=rng)
    # Deliberately compute all experts before combining them, independently of
    # the selected-token implementation used by the inference path.
    scores = block.gate(x).sigmoid()
    choice = (scores + block.e_score_correction_bias).topk(2).indices
    values = scores.gather(-1, choice)
    weights = torch.zeros_like(scores).scatter_(
        -1, choice, 4 * values / values.sum(-1, keepdim=True)
    )
    outputs = []
    for idx in range(4):
        gate = torch.nn.functional.silu(x @ block.experts.gate_proj[idx].T)
        up = x @ block.experts.up_proj[idx].T
        outputs.append((gate * up) @ block.experts.down_proj[idx].T)
    routed = (torch.stack(outputs, dim=-2) * weights[..., None]).sum(-2)
    shared = block.shared_expert
    target = routed + shared.down_proj(
        torch.nn.functional.silu(shared.gate_proj(x)) * shared.up_proj(x)
    )
    torch.testing.assert_close(block(x), target)
    if robotwin:
        # Exercise the CUDA reference with CPU FP32 tensors.
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
        torch.testing.assert_close(block(x), target)


@torch.no_grad()
def test_portable_experts_weight_before_down_and_round_after_route_sum():
    block = RoutedMLP(
        ExpertConfig(width=2, experts=4, top_k=4, expert_size=2, shared_size=1)
    ).bfloat16()
    for param in block.parameters():
        param.zero_()
    x = torch.tensor([[1, 0]], dtype=torch.bfloat16)
    choice = torch.tensor([[2, 0, 1, 3]])
    block.experts.gate_proj[:, :, 0] = 32
    block.experts.up_proj[0, :, 0] = x.new_tensor([1.25, 1.5]) / 32
    block.experts.down_proj[0] = x.new_tensor([[0.5, 0.5], [-1.5, 0.25]])
    weights = x.new_tensor([[0, 2.921875, 0, 0]])
    result = block._selected_experts(x, choice, weights)
    torch.testing.assert_close(result, x.new_tensor([[4, -4.375]]), rtol=0, atol=0)

    block.experts.up_proj[:, :, 0] = 1 / 32
    block.experts.down_proj.zero_()
    block.experts.down_proj[:, :, 0] = x.new_tensor(
        [[256, 0], [1, 1], [-256, 0], [2, 0]]
    )
    result = block._selected_experts(x, choice, torch.ones_like(weights))
    torch.testing.assert_close(result, x.new_tensor([[3, 1]]), rtol=0, atol=0)

    # In FP32 the expert-number order loses the unit contribution, while
    # top-k slot order cancels the two large contributions first.
    block.float()
    block.experts.down_proj[0, 0, 0] = 2**24
    block.experts.down_proj[2, 0, 0] = -(2**24)
    result = block._selected_experts(
        x.float(), choice, torch.ones_like(weights).float()
    )
    torch.testing.assert_close(result, torch.tensor([[3.0, 1.0]]), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("robotwin", "available"),
    [
        (False, (True, True)),
        (True, (True, True)),
        (True, (False, False)),
        (True, (True, False)),
    ],
)
def test_quality_selects_experts_and_graph_per_request(
    tiny_policy, observation, monkeypatch, robotwin, available
):
    from sglang.kernels.ops import diffusion

    # Simulate grouped GEMM on CPU and verify the fallback stays portable.
    grouped = Mock(side_effect=lambda x, *_: torch.zeros_like(x))
    portable = Mock(side_effect=lambda x, *_: torch.zeros_like(x))
    monkeypatch.setitem(diffusion.__dict__, "lingbot_vla_routed_experts", grouped)
    monkeypatch.setattr(RoutedMLP, "_selected_experts", portable)
    for layer, enabled in zip(tiny_policy.action_model.layers, available, strict=True):
        layer.mlp.expert_config = replace(
            layer.mlp.expert_config, release_cuda_experts=enabled, is_robotwin=robotwin
        )
    prefix_forward = Mock(wraps=tiny_policy.prefix_model.forward)
    monkeypatch.setattr(tiny_policy.prefix_model, "forward", prefix_forward)
    graph = tiny_policy.action_graph = Mock()
    graph.run.side_effect = lambda fn, inputs, *, key: fn(*inputs)
    for quality in ("exact", "high", "lossless", "extra-high"):
        canonical = "lossless" if quality == "extra-high" else quality
        expected = 0 if robotwin and quality != "high" else sum(available)
        prefix_forward.reset_mock()
        grouped.reset_mock()
        portable.reset_mock()
        tiny_policy.predict(
            observation, noise=None, seed=41, num_steps=10, quality=quality
        )
        assert grouped.call_count == 10 * expected
        assert portable.call_count == 10 * (len(available) - expected)
        assert graph.run.call_args.kwargs["key"] == canonical
        grouped.reset_mock()
        tiny_policy.predict_grouped(
            [observation] * 2, [None] * 2, [41, 42], 1, quality=quality
        )
        assert grouped.call_count == expected
        assert [call.kwargs["quality"] for call in prefix_forward.call_args_list] == [
            canonical,
            canonical,
        ]


def test_request_bypasses_ten_step_graph(tiny_policy, observation):
    args = {"noise": None, "num_steps": 10, "seed": 17}
    expected = tiny_policy.predict(observation, **args)
    tiny_policy.action_graph = Mock()
    actual = tiny_policy.predict(observation, **args, enable_cuda_graph=False)
    tiny_policy.action_graph.run.assert_not_called()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
@pytest.mark.parametrize("tiny_policy", [torch.bfloat16], indirect=True)
def test_context_graph_replays_across_camera_masks_and_batch_sizes(
    tiny_policy, observation
):
    from sglang.multimodal_gen.runtime.vla.cuda_graph import VLATensorGraphRunner

    model = tiny_policy.cuda()
    model.device = torch.device("cuda")
    prefix = model.prefix_model
    prefix.context_graph = VLATensorGraphRunner("context", enabled=True, max_entries=2)
    samples = []
    cases = (
        ((1, 0, 1), (8, 0, 0)),
        ((0, 1, 1), (9, 10, 0)),
        ((1, 1, 1), (10, 11, 12)),
    )
    for i, (mask, tokens) in enumerate(cases):
        sample = {k: v.clone() for k, v in observation.items()}
        sample["images"] = torch.cat(
            [sample["images"] + i + camera for camera in range(3)], dim=1
        )
        sample["image_grid_thw"] = sample["image_grid_thw"].repeat(1, 3, 1)
        sample["img_masks"] = torch.tensor([mask], dtype=torch.bool)
        sample["lang_tokens"] = torch.tensor([tokens])
        sample["lang_masks"] = sample["lang_tokens"] != 0
        samples.append(sample)

    # Use the original boolean-index update as the eager reference. Each camera
    # in the tiny model contributes [start, one patch, end].
    def save_features(_module, _args, output):
        features.append(output)
        return torch.zeros_like(output)

    def add_visible_features(_module, args):
        hidden = args[0]
        visual_positions = torch.zeros_like(hidden[..., 0], dtype=torch.bool)
        visual_positions[:, [1, 4, 7]] = camera_mask
        hidden[visual_positions] += features[0][camera_mask.flatten()]

    merger = prefix.qwen.visual.deepstack_merger_list[0]
    next_norm = prefix.qwen.language_model.layers[1].input_layernorm
    one, two, three = samples
    short = one.copy()
    for key in ("lang_tokens", "lang_masks"):
        short[key] = one[key][:, :-1]
    for batch in (
        [one],
        [two, one],
        [one, two],
        [three],
        [short],  # BS1 was the most recent hit, so this new shape evicts BS2.
        [one],
        [two, one],
        [one, two, three],
    ):
        args = (batch, [None] * len(batch), range(len(batch)), 2)
        camera_mask = torch.cat([obs["img_masks"] for obs in batch]).to(model.device)
        features = []
        contexts = []
        with prefix.register_forward_hook(lambda mod, args, out: contexts.append(out)):
            with (
                merger.register_forward_hook(save_features),
                next_norm.register_forward_pre_hook(add_visible_features),
            ):
                expected = model.predict_grouped(*args, enable_cuda_graph=False)
            actual = model.predict_grouped(*args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Compare every layer's K/V, the attention mask, and the action RoPE offset.
        torch.testing.assert_close(contexts[1], contexts[0], rtol=0, atol=0)
    info = prefix.context_graph.cache_info()
    assert (info.captures, info.hits, info.misses) == (4, 3, 4)
    assert info.evictions == 2 and info.failures == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_action_graph_refreshes_inputs_and_preserves_previous_result(
    tiny_policy, observation
):
    from sglang.multimodal_gen.runtime.vla.cuda_graph import VLATensorGraphRunner

    model = tiny_policy.cuda()
    model.device = torch.device("cuda")
    expert = replace(model.action_model.layers[0].mlp.expert_config, is_robotwin=True)
    for layer in model.action_model.layers:
        layer.mlp.expert_config = expert
    changed = {key: value.clone() for key, value in observation.items()}
    changed["images"].neg_()
    changed["lang_tokens"][0, 0] += 1
    changed["state"].fill_(0.5)
    short = dict(changed)
    short["lang_tokens"] = short["lang_tokens"][:, :-1]
    short["lang_masks"] = short["lang_masks"][:, :-1]
    cases = [
        (observation, 41, 10),
        (changed, 52, 10),
        (short, 53, 10),
        (observation, 54, 2),
        (changed, 55, 10),  # The previous shape was evicted and must be recaptured.
    ]

    def predict(case):
        sample, seed, steps = case
        return model.predict(sample, seed=seed, noise=None, num_steps=steps)

    expected = [predict(case) for case in cases]
    model.action_graph = VLATensorGraphRunner(
        "LingBot action", enabled=True, max_entries=1
    )
    actual = [predict(case) for case in cases]
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    info = model.action_graph.cache_info()
    assert (info.captures, info.hits, info.misses, info.evictions, info.failures) == (
        3,
        1,
        3,
        2,
        0,
    )
    # Single and grouped calls share this one-entry LRU. BS9 bypasses it.
    for seed, size in enumerate((*range(2, 10), 8), start=11):
        samples = [observation] * (size - 1) + [changed]
        args = (samples, [None] * size, range(seed, seed + size), 10)
        eager = model.predict_grouped(*args, enable_cuda_graph=False)
        before = model.action_graph.cache_info()
        torch.testing.assert_close(model.predict_grouped(*args), eager, rtol=0, atol=0)
        if size == 9:
            assert model.action_graph.cache_info() == before
    grouped = model.action_graph.cache_info()
    assert grouped.captures == info.captures + 7
    assert grouped.evictions == info.evictions + 7
    assert grouped.hits == info.hits + 1
    torch.testing.assert_close(predict(cases[-1]), expected[-1], rtol=0, atol=0)
    assert model.action_graph.cache_info().captures == grouped.captures + 1


@pytest.mark.parametrize("requested", [None, "release", "1" * 40])
def test_resolve_snapshot_with_hub_offline(tmp_path, monkeypatch, requested):
    repo = "robbyant/lingbot-vla-v2-6b"
    revision = "1" * 40
    snapshot = tmp_path / "models--robbyant--lingbot-vla-v2-6b" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    refs = snapshot.parents[1] / "refs"
    refs.mkdir()
    (refs / "main").write_text(revision)
    (refs / "release").write_text(revision)
    (snapshot / "config.json").write_text("{}")
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    assert _release_path(repo, requested) == (snapshot, None)
