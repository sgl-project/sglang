# SPDX-License-Identifier: Apache-2.0
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from huggingface_hub import constants as hub_constants
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers import Qwen3VLConfig

from sglang.kernels import PlatformInfo, select_kernel
from sglang.multimodal_gen.runtime.distributed import parallel_state
from sglang.multimodal_gen.runtime.loader.utils import initialize_model
from sglang.multimodal_gen.runtime.models.vlas import (
    LingbotVlaV2Policy,
    lingbot_vla_v2_core,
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
from sglang.multimodal_gen.runtime.utils.device_errors import DiffusionRuntimeError
from sglang.multimodal_gen.runtime.vla.cuda_graph import VLATensorGraphRunner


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
    return _make_checkpoint(tmp_path_factory, kv_heads=2)


@pytest.fixture(scope="module")
def tp_checkpoint(tmp_path_factory):
    # Keep the original single-rank fixture and give TP4 one KV head per rank.
    return _make_checkpoint(tmp_path_factory, kv_heads=4)


def _make_checkpoint(tmp_path_factory, kv_heads):
    root = tmp_path_factory.mktemp("lingbot-policy")
    text = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 2 * kv_heads,
        "num_key_value_heads": kv_heads,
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
    _, policy, _ = reference_checkpoint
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


@pytest.mark.parametrize("arch", [(7, 5), (8, 0), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_base_loader_selects_cuda_experts_and_graph(tmp_path, monkeypatch, arch):
    # An empty module exercises the CUDA loader settings on CPU-only machines.
    model = nn.Module()
    model.action_graph = None

    def initialize(cls, kwargs, dtype, device):
        expert = kwargs["expert"]
        assert expert.release_cuda_experts == (arch >= (8, 0))
        assert expert.release_cuda_norm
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
            device="cuda",
            inputs_normalized=True,
            enable_action_cuda_graph=True,
        )
        assert (model.action_graph is not None) == (arch >= (8, 0))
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
        inputs_normalized=True, dit_precision=option, enable_action_cuda_graph=False
    )
    args = SimpleNamespace(pipeline_config=config, revision="release", tp_size=2)
    assert pipeline.load_modules(args) == {"policy": load.return_value}
    load.assert_called_once_with(
        pipeline.model_path,
        device=target,
        revision="release",
        inputs_normalized=True,
        dtype=dtype,
        tp_size=2,
        enable_action_cuda_graph=False,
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


def _load_and_check_local_weights(model, reference, root, dtype, group, monkeypatch):
    # Derive each rank's expected slice from the actual dense and local shapes,
    # independently of the loader's shard metadata.
    dense_state = reference.state_dict()
    split_axes, expected_reads = {}, {}
    for name, param in model.named_parameters():
        full = dense_state[name]
        if full.shape == param.shape:
            continue
        (axis,) = [i for i, size in enumerate(full.shape) if size != param.shape[i]]
        width = param.shape[axis]
        assert full.shape[axis] == width * group.world_size
        split_axes[name] = axis
        index = [slice(None)] * full.ndim
        start = group.rank_in_group * width
        index[axis] = slice(start, start + width)
        expected_reads[_raw_name(name)] = tuple(index)
    assert set(split_axes.values()) == {0, 1, 2}
    seen = set()

    @contextmanager
    def checked_open(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:

            def get_tensor(name):
                assert name not in expected_reads
                return handle.get_tensor(name)

            def get_slice(name):
                view = handle.get_slice(name)
                if name not in expected_reads:
                    return view

                def read(index):
                    assert index == expected_reads[name]
                    seen.add(name)
                    return view[index]

                checked = MagicMock(wraps=view)
                checked.__getitem__.side_effect = read
                return checked

            yield SimpleNamespace(
                keys=handle.keys, get_tensor=get_tensor, get_slice=get_slice
            )

    with monkeypatch.context() as patch:
        patch.setattr(lingbot_vla_v2_policy, "safe_open", checked_open)
        _load_weights(model, root, dtype=dtype, device="cpu", tp_group=group)
    assert seen == expected_reads.keys()
    for name, axis in split_axes.items():
        actual = model.get_parameter(name)
        assert actual.lingbot_tp_dim == axis
        expected = dense_state[name].chunk(group.world_size, axis)[group.rank_in_group]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize(
    ("dtype", "batched"),
    [(torch.float32, False), (torch.float32, True), (torch.bfloat16, False)],
)
def test_parallel_heads_experts_and_actions(
    tp_checkpoint, observation, monkeypatch, tp_size, dtype, batched
):
    root, _, config = tp_checkpoint
    store = torch.distributed.HashStore()

    def new_group(rank):
        group = torch.distributed.ProcessGroupGloo(
            store, rank, tp_size, timedelta(seconds=30)
        )

        def reduce(tensor):
            assert tensor.dtype == torch.float32
            group.allreduce([tensor]).wait()
            return tensor

        def broadcast(tensor):
            group.broadcast(tensor, 0).wait()
            return tensor

        return SimpleNamespace(
            world_size=tp_size,
            rank_in_group=rank,
            is_first_rank=rank == 0,
            all_reduce=reduce,
            broadcast=broadcast,
        )

    def infer(model):
        with torch.inference_mode():
            for layer in model.action_model.layers:
                layer.mlp.use_batched_experts = batched
            kv, mask, offset = model.prefix_model(**prefix_inputs)
            prediction = model.action_model(state, noise, (kv, mask, offset), 2)
            return kv, prediction

    state = observation["state"].to(dtype)
    prefix_inputs = {k: v for k, v in observation.items() if k != "state"}
    prefix_inputs["images"] = prefix_inputs["images"].to(dtype)
    noise = torch.linspace(-1, 1, 20).view(1, 5, 4).to(dtype)
    cpu = torch.device("cpu")
    reference = initialize_model(LingbotVlaV2Policy, config, dtype, cpu)
    _load_weights(reference, root, dtype=dtype, device=cpu)
    full_kv, expected = infer(reference)
    with ThreadPoolExecutor(tp_size) as pool:
        models = []
        for group in pool.map(new_group, range(tp_size)):
            monkeypatch.setattr(parallel_state, "_TP", group)
            local = initialize_model(
                LingbotVlaV2Policy, {**config, "tp_size": tp_size}, dtype, cpu
            )
            _load_and_check_local_weights(
                local, reference, root, dtype, group, monkeypatch
            )
            language = local.prefix_model.qwen.language_model.layers[0]
            mlp = local.action_model.layers[0].mlp
            assert language.mlp.up_proj.weight.shape == (48 // tp_size, 32)
            assert mlp.experts.gate_proj.shape == (3, 12 // tp_size, 16)
            assert mlp.experts.up_proj.shape == (3, 12 // tp_size, 16)
            assert mlp.experts.down_proj.shape == (3, 16, 12 // tp_size)
            assert mlp.shared_expert.up_proj.weight.shape == (8 // tp_size, 16)
            models.append(local)
        results = list(pool.map(infer, models))

        # A mixed batch must follow rank zero's seed and explicit noise per row.
        def grouped(model, rank):
            explicit = torch.full((50, 4), rank + 0.5, dtype=dtype)
            actions = model.predict_grouped(
                [observation, {**observation, "state": state + 1}],
                [None, explicit],
                [17 + rank, 42],
                num_steps=2,
            )
            assert (explicit == rank + 0.5).all()
            return actions

        expected_batch = grouped(reference, 0)
        batches = list(pool.map(grouped, models, range(tp_size)))
        for actions in batches:
            torch.testing.assert_close(actions, batches[0], atol=0, rtol=0)
            torch.testing.assert_close(actions, expected_batch)
    for rank, (kv, actual) in enumerate(results):
        for pair, target in zip(kv, full_kv, strict=True):
            for cache, full in zip(pair, target, strict=True):
                torch.testing.assert_close(
                    cache, full.chunk(tp_size, dim=2)[rank], atol=2e-5, rtol=2e-5
                )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, results[0][1], atol=0, rtol=0)


@pytest.mark.parametrize(
    ("kv_heads", "expert_width", "group_size", "message"),
    [
        (3, 12, 4, "KV heads"),
        (4, 15, 4, "routed expert intermediate size"),
        (4, 12, 2, "group size"),
    ],
)
def test_invalid_tensor_parallel_layout(
    monkeypatch, kv_heads, expert_width, group_size, message
):
    config = SimpleNamespace(
        text_config=SimpleNamespace(
            num_attention_heads=8, num_key_value_heads=kv_heads, intermediate_size=48
        )
    )
    monkeypatch.setattr(
        lingbot_vla_v2_core,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=group_size),
    )
    with pytest.raises(ValueError, match=message):
        LingbotVlaV2Policy(
            config, ExpertConfig(expert_size=expert_width), "cpu", tp_size=4
        )


@pytest.mark.parametrize("batched", [False, True])
def test_moe_correction_selects_experts_without_changing_weights(batched):
    block = RoutedMLP(
        ExpertConfig(width=3, experts=4, top_k=2, expert_size=4, shared_size=3)
    )
    block.use_batched_experts = batched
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


def test_request_bypasses_ten_step_graph(tiny_policy, observation):
    args = {"noise": None, "num_steps": 10, "seed": 17}
    expected = tiny_policy.predict(observation, **args)
    tiny_policy.action_graph = Mock()
    actual = tiny_policy.predict(observation, **args, enable_cuda_graph=False)
    tiny_policy.action_graph.run.assert_not_called()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
@pytest.mark.parametrize("fail_registration", [False, True])
def test_tp_graph_registration_before_replay(fail_registration):
    # Only the public TP group context should be needed to capture a graph.
    events = []

    @contextmanager
    def graph_capture(ctx):
        with torch.cuda.stream(ctx.stream):
            events.append("enter")
            yield
            assert not torch.cuda.is_current_stream_capturing()
            events.append("register")
            if fail_registration:
                raise RuntimeError("registration failed")

    def forward(x):
        events.append(
            "capture" if torch.cuda.is_current_stream_capturing() else "eager"
        )
        return (x + 1,)

    runner = VLATensorGraphRunner(
        "test",
        enabled=True,
        max_entries=1,
        tp_group=SimpleNamespace(graph_capture=graph_capture),
    )
    x = torch.ones(2, device="cuda")
    if fail_registration:
        with pytest.raises(DiffusionRuntimeError, match="registration failed"):
            runner.run(forward, (x,))
    else:
        torch.testing.assert_close(runner.run(forward, (x,))[0], x + 1)
        torch.testing.assert_close(runner.run(forward, (x + 2,))[0], x + 3)
    # A local eager retry could enter collectives while peers are replaying.
    assert events == ["eager", "enter", "capture", "register"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_action_graph_refreshes_inputs_and_preserves_previous_result(
    tiny_policy, observation
):
    model = tiny_policy.cuda()
    model.device = torch.device("cuda")
    for layer in model.action_model.layers:
        layer.mlp.use_batched_experts = True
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
    model.grouped_action_graph = VLATensorGraphRunner(
        "LingBot grouped action", enabled=True, max_entries=2
    )
    for size, seed in ((2, 11), (4, 17), (2, 23)):
        args = (
            [observation, changed] * (size // 2),
            [None] * size,
            range(seed, seed + size),
            10,
        )
        eager = model.predict_grouped(*args, enable_cuda_graph=False)
        torch.testing.assert_close(model.predict_grouped(*args), eager, rtol=0, atol=0)
    grouped = model.grouped_action_graph.cache_info()
    assert (grouped.captures, grouped.hits, grouped.evictions) == (2, 1, 0)
    torch.testing.assert_close(predict(cases[-1]), expected[-1], rtol=0, atol=0)
    assert model.action_graph.cache_info().captures == info.captures

    from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
        _release_device_state,
    )

    # The sleep/wake controller calls this before migrating model parameters.
    _release_device_state(model)
    assert model.action_graph.cache_info().size == 0
    assert model.grouped_action_graph.cache_info().size == 0
    torch.testing.assert_close(predict(cases[-1]), expected[-1], rtol=0, atol=0)
    assert model.action_graph.cache_info().captures == info.captures + 1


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
