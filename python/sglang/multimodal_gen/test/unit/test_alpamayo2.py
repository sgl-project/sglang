# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the NVIDIA Alpamayo 2 Super port (tiny random weights)."""

import math

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.configs.sample.alpamayo2 import Alpamayo2SamplingParams
from sglang.multimodal_gen.runtime.models.vlas.alpamayo2 import (
    Alpamayo2Cache,
    Alpamayo2Model,
    Alpamayo2SamplingConfig,
)
from sglang.multimodal_gen.runtime.vla.alpamayo2 import (
    SPECIAL_TOKENS,
    UnicycleActionSpace,
    build_messages,
    encode_history_tokens,
    fill_history_tokens,
    parse_observation,
    split_reasoning,
)

IMAGE_PAD, VISION_START, VISION_END = 151655, 151652, 151653
FUTURE_START = 155681


def _straight_history(speed: float = 5.0) -> tuple[torch.Tensor, torch.Tensor]:
    steps = torch.arange(16, dtype=torch.float32)
    xyz = torch.zeros(16, 3)
    xyz[:, 0] = -(15 - steps) * speed * 0.1
    return xyz, torch.eye(3).expand(16, 3, 3).clone()


def test_unicycle_zero_action_keeps_speed_and_heading():
    space = UnicycleActionSpace(accel_std=1.0, curvature_std=1.0)
    xyz, rot = _straight_history(5.0)
    assert space.current_speed(xyz[None], rot[None]).item() == pytest.approx(
        5.0, abs=1e-3
    )
    future, future_rot = space.action_to_trajectory(
        torch.zeros(1, 64, 2), xyz[None], rot[None]
    )
    expected = 0.5 * torch.arange(1, 65, dtype=torch.float32)
    torch.testing.assert_close(future[0, :, 0], expected, atol=2e-3, rtol=0)
    torch.testing.assert_close(future[0, :, 1], torch.zeros(64), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        future_rot[0], torch.eye(3).expand(64, 3, 3), atol=1e-6, rtol=0
    )


def test_unicycle_constant_curvature_turns_left():
    space = UnicycleActionSpace(curvature_std=0.1)
    xyz, rot = _straight_history(5.0)
    action = torch.zeros(1, 64, 2)
    action[..., 1] = 0.5  # 0.05 1/m
    future, future_rot = space.action_to_trajectory(action, xyz[None], rot[None])
    yaw = torch.atan2(future_rot[0, -1, 1, 0], future_rot[0, -1, 0, 0]).item()
    # Arc length 32 m at curvature 0.05 turns the car by 1.6 rad.
    assert yaw == pytest.approx(1.6, abs=2e-2)
    assert future[0, -1, 1].item() > 10


def test_action_statistics_follow_the_build_dtype():
    space = UnicycleActionSpace(accel_std=0.6810426736454882).rounded_to(torch.bfloat16)
    assert (
        space.accel_std == torch.tensor(0.6810426736454882, dtype=torch.bfloat16).item()
    )


def test_history_tokens_quantize_the_steps():
    xyz, _ = _straight_history(5.0)
    tokens = encode_history_tokens(xyz[None], pad_origin_at_beginning=False)
    assert tokens.shape == (1, 45)
    step = round((0.5 + 4) / 8 * 999)
    assert tokens[0, 0::3].tolist() == [step] * 15
    assert tokens[0, 1::3].tolist() == [round(4 / 8 * 999)] * 15

    ids = torch.tensor([[1, 9, 9, 2]])
    torch.testing.assert_close(
        fill_history_tokens(ids, torch.tensor([[5, 6]]), 9),
        torch.tensor([[1, 5, 6, 2]]),
    )
    with pytest.raises(ValueError, match="placeholders"):
        fill_history_tokens(ids, torch.tensor([[5, 6, 7]]), 9)


def test_prompt_and_reasoning_text():
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 2
    messages = build_messages(
        [("camera_front_wide_120fov", frames)], num_history_tokens=3
    )
    user = messages[1]["content"]
    assert user[0] == {"type": "text", "text": "Front camera: "}
    assert [part["type"] for part in user[1:5]] == ["text", "image", "text", "image"]
    assert user[-2]["text"].count(SPECIAL_TOKENS["traj_history"]) == 3
    assert user[-1]["text"].endswith("then output the future trajectory.")

    cot, meta = split_reasoning(
        "The light is red, so stop. Longitudinal: stop<|traj_future_start|><|traj_future|>"
    )
    assert (cot, meta) == ("The light is red, so stop.", "Longitudinal: stop")


def test_parse_observation_checks_cameras_and_history():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    xyz, rot = _straight_history()
    observation = {
        "images": {
            "camera_front_tele_30fov": [frame] * 4,
            "camera_front_wide_120fov": [frame] * 4,
        },
        "ego_history_xyz": xyz.tolist(),
        "ego_history_rot": rot.tolist(),
    }
    parsed = parse_observation(observation, num_frames=4)
    assert parsed.cameras == ["camera_front_wide_120fov", "camera_front_tele_30fov"]
    assert parsed.frames.shape == (2, 4, 3, 8, 8)
    with pytest.raises(ValueError, match="unknown cameras"):
        parse_observation(dict(observation, images={"front": [frame] * 4}))
    with pytest.raises(ValueError, match="4 frames"):
        parse_observation(
            dict(observation, images={"camera_front_wide_120fov": [frame] * 2}),
            num_frames=4,
        )
    with pytest.raises(ValueError, match="ego_history_xyz"):
        parse_observation(dict(observation, ego_history_xyz=[[0.0, 0.0, 0.0]]))


def test_sampling_params_validation():
    assert Alpamayo2SamplingParams(temperature=0.0).temperature == 0.0
    with pytest.raises(ValueError, match="top_p"):
        Alpamayo2SamplingParams(top_p=0.0)
    for temperature in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="temperature"):
            Alpamayo2SamplingParams(temperature=temperature)
    with pytest.raises(ValueError, match="num_traj_samples"):
        Alpamayo2SamplingParams(num_traj_samples=0)
    options = Alpamayo2SamplingParams(
        num_traj_samples=2, observation={"images": {}}
    ).build_request_extra()["alpamayo2"]["options"]
    assert options["num_traj_samples"] == 2 and options["temperature"] is None


# ---------------------------------------------------------------------------
# Tiny random model


def _tiny_config() -> dict:
    rope = {
        "mrope_interleaved": True,
        "mrope_section": [4, 2, 2],
        "rope_type": "default",
    }
    text = dict(
        model_type="qwen3_vl_text",
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=155776,
        rms_norm_eps=1e-6,
        rope_theta=5000000,
        rope_scaling=rope,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    vision = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=32,
        deepstack_visual_indexes=[0],
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        num_position_embeddings=64,
        hidden_act="gelu_pytorch_tanh",
    )
    expert_text = dict(text, hidden_size=24, intermediate_size=48)
    return {
        "enable_expert": True,
        "history_vocab_size": 1000,
        "future_vocab_size": 3000,
        "traj_ids": {
            "future_start": FUTURE_START,
            "history_id0": 151669,
            "future_id0": 152669,
        },
        "vlm_config": {
            "model_type": "qwen3_vl",
            "image_token_id": IMAGE_PAD,
            "video_token_id": 151656,
            "vision_start_token_id": VISION_START,
            "vision_end_token_id": VISION_END,
            "text_config": text,
            "vision_config": vision,
        },
        "expert_config": {
            "llm_config": expert_text,
            "expert_non_causal_attention": True,
            "action_space_cfg": {
                "_target_": "x.UnicycleAccelCurvatureActionSpace",
                "accel_std": 0.7,
                "curvature_std": 0.03,
                "n_waypoints": 8,
            },
            "action_in_proj_cfg": {
                "_target_": "x.PerWaypointActionInProjV2",
                "hidden_size": 16,
                "num_enc_layers": 2,
            },
            "diffusion_cfg": {"int_method": "euler"},
        },
    }


@pytest.fixture
def tiny(srt_runtime):
    torch.manual_seed(0)
    model = Alpamayo2Model(_tiny_config()).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0, 0.1)
    input_ids = torch.tensor(
        [[11, 12, VISION_START, IMAGE_PAD, VISION_END, 13, 14, 15, 16]]
    )
    inputs = {
        "input_ids": input_ids,
        "pixel_values": torch.randn(4, 3 * 2 * 16 * 16),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }
    yield model, inputs


def _cache(model, samples=1, capacity=64):
    text = model.vlm_config.text_config
    return Alpamayo2Cache.allocate(
        layers=text.num_hidden_layers,
        samples=samples,
        kv_heads=text.num_key_value_heads,
        capacity=capacity,
        head_dim=text.head_dim,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )


def test_cached_decode_matches_a_fresh_prefill(tiny):
    model, inputs = tiny
    continuation = torch.tensor([[21, 22, 23]])
    cache = _cache(model)
    delta = model.prefill(
        inputs["input_ids"], inputs["pixel_values"], inputs["image_grid_thw"], cache
    )
    embed = model.vlm.get_input_embeddings()
    current = inputs["input_ids"][:, -1:]
    for token in [*continuation[0].tolist(), None]:
        position = (cache.length + delta).reshape(1, 1, 1).expand(3, 1, 1)
        hidden = model._decoder_forward(embed(current), position, cache)
        current = torch.tensor([[token]]) if token is not None else None
    cached = model.lm_head(hidden[:, -1])

    full_ids = torch.cat(
        [inputs["input_ids"], continuation, torch.tensor([[24]])], dim=1
    )
    fresh = _cache(model)
    model.prefill(full_ids, inputs["pixel_values"], inputs["image_grid_thw"], fresh)
    # The fresh prefill stops before its last token: it ends at the same state.
    assert fresh.length == cache.length
    torch.testing.assert_close(
        fresh.key[:, :, :, : cache.length], cache.key[:, :, :, : cache.length]
    )
    position = (fresh.length + delta).reshape(1, 1, 1).expand(3, 1, 1)
    hidden = model._decoder_forward(
        embed(torch.tensor([[24]])), position, _clone(fresh)
    )
    hidden_cached = model._decoder_forward(
        embed(torch.tensor([[24]])), position, _clone(cache)
    )
    torch.testing.assert_close(hidden, hidden_cached)
    assert cached.shape == (1, 155776)


def _clone(cache):
    return Alpamayo2Cache(
        key=cache.key.clone(), value=cache.value.clone(), length=cache.length
    )


def test_decode_stops_one_token_after_every_sample_reached_the_trajectory(tiny):
    model, inputs = tiny
    forced = torch.tensor(
        [[30, FUTURE_START, 31, 32, 33], [30, 31, 32, FUTURE_START, 34]]
    )
    cache = _cache(model, samples=2)
    cache.length = 0
    one = _cache(model)
    delta = model.prefill(
        inputs["input_ids"], inputs["pixel_values"], inputs["image_grid_thw"], one
    )
    cache.key[:, :] = one.key
    cache.value[:, :] = one.value
    cache.length = one.length
    generated = model.decode(
        inputs["input_ids"][0, -1],
        delta,
        cache,
        Alpamayo2SamplingConfig(),
        forced_tokens=forced,
    )
    # The second sample stops at step 4; one more forward stores its K/V.
    assert generated.shape == (2, 4)
    assert cache.length == one.length + 5


def test_expert_ignores_tokens_after_the_trajectory_start(tiny):
    model, inputs = tiny
    config = Alpamayo2SamplingConfig(num_samples=1, num_inference_steps=3)
    noise = torch.randn(1, 8, 2)
    history_xyz, history_rot = _straight_history()
    outputs = [
        model.predict(
            inputs,
            history_xyz,
            history_rot,
            config,
            noise=noise,
            forced_tokens=torch.tensor([[40, FUTURE_START, tail]]),
        )
        for tail in (41, 99)
    ]
    torch.testing.assert_close(outputs[0].actions, outputs[1].actions)
    assert outputs[0].generated == [[40, FUTURE_START]]
    assert outputs[0].xyz.shape == (1, 8, 3) and outputs[0].rot.shape == (1, 8, 3, 3)

    other = model.predict(
        inputs,
        history_xyz,
        history_rot,
        config,
        noise=noise,
        forced_tokens=torch.tensor([[42, FUTURE_START, 41]]),
    )
    assert not torch.allclose(other.actions, outputs[0].actions)


def test_sampling_masks_trajectory_tokens_and_text_eos(tiny):
    model, _ = tiny
    model.set_text_eos_ids([151645, 151643, FUTURE_START])
    assert model.blocked_ids == [151643, 151645]
    hidden = torch.zeros(1, 1, 32)
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[151669 + 5, 0] = 100.0
        model.lm_head.weight[151645, 0] = 90.0
        model.lm_head.weight[7, 0] = 1.0
    hidden[..., 0] = 1.0
    config = Alpamayo2SamplingConfig(temperature=0.0)
    assert model._sample(hidden, config, None).item() == 7
    generator = torch.Generator().manual_seed(0)
    sampled = model._sample(hidden, Alpamayo2SamplingConfig(top_p=0.98), generator)
    assert not (151669 <= sampled.item() < 155669) and sampled.item() not in (
        151645,
        151643,
    )


def test_weight_names_map_onto_the_model(tiny):
    model, _ = tiny
    assert model._param_name(
        "vlm.model.language_model.layers.0.mlp.up_proj.weight"
    ) == ("vlm.language_model.layers.0.mlp.up_proj.weight")
    assert model._param_name("vlm.model.visual.blocks.0.attn.qkv.weight") == (
        "vlm.visual.blocks.0.attn.qkv_proj.weight"
    )
    assert model._param_name("vlm.lm_head.weight") == "lm_head.weight"
    assert model._param_name("expert.expert.norm.weight") == "expert.norm.weight"
    assert model._param_name("expert.action_in_proj.encoder.trunk.0.weight") == (
        "action_in_proj.encoder.trunk.0.weight"
    )
    params = dict(model.named_parameters())
    weights = [
        (name.replace("vlm.", "vlm.model.", 1) if name.startswith("vlm.") else name, p)
        for name, p in params.items()
    ]
    renamed = []
    for name, p in weights:
        if name.startswith("vlm.model.visual.") and ".qkv_proj." in name:
            name = name.replace(".qkv_proj.", ".qkv.")
        elif name == "lm_head.weight":
            name = "vlm.lm_head.weight"
        elif name.startswith(("expert.",)):
            name = "expert.expert." + name[len("expert.") :]
        elif name.startswith(("action_in_proj.", "action_out_proj.")):
            name = "expert." + name
        if ".self_attn.qkv_proj." in name:
            attn = (
                model.expert.layers[0].self_attn
                if name.startswith("expert.")
                else model.vlm.language_model.layers[0].self_attn
            )
            parts = p.split([attn.q_size, attn.kv_size, attn.kv_size])
            for key, part in zip(("q", "k", "v"), parts):
                renamed.append(
                    (name.replace("qkv_proj", key + "_proj"), part.detach().clone())
                )
        elif ".mlp.gate_up_proj." in name:
            for key, part in zip(("gate", "up"), p.chunk(2)):
                renamed.append(
                    (name.replace("gate_up_proj", key + "_proj"), part.detach().clone())
                )
        else:
            renamed.append((name, p.detach().clone()))
    renamed.append(("expert.action_in_proj.sinus.0.freqs", torch.zeros(1, 10)))
    expected = {name: p.detach().clone() for name, p in params.items()}
    with torch.no_grad():
        for p in params.values():
            p.zero_()
    assert len(model.load_weights(renamed)) == len(params)
    for name, p in params.items():
        torch.testing.assert_close(p, expected[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="checkpoint misses"):
        model.load_weights((n, t) for n, t in renamed if ".self_attn.k_proj." not in n)
    assert math.isfinite(float(sum(p.sum() for p in model.parameters())))


def test_static_decode_step_matches_the_cached_decode(tiny):
    """The CUDA-graph decode step (fixed shapes, masked full cache) on CPU."""
    model, inputs = tiny
    tokens = [21, FUTURE_START, 23]
    eager = _cache(model, samples=2)
    one = _cache(model)
    delta = model.prefill(
        inputs["input_ids"], inputs["pixel_values"], inputs["image_grid_thw"], one
    )
    eager.key[:, :] = one.key
    eager.value[:, :] = one.value
    eager.length = one.length
    static = _clone(eager)
    static.key[:, :, :, one.length :] = 7.0  # stale slots must stay masked
    static.value[:, :, :, one.length :] = 7.0

    embed = model.vlm.get_input_embeddings()
    current = inputs["input_ids"][:, -1:].expand(2, 1)
    length = torch.tensor([one.length])
    for token in [*tokens, None]:
        position = (eager.length + delta).reshape(1, 1, 1).expand(3, 2, 1)
        expected = model.lm_head(
            model._decoder_forward(embed(current), position, eager)[:, -1]
        )
        actual = model._decoder_step_static(current, length, delta.reshape(1), static)
        torch.testing.assert_close(actual, expected.float())
        assert int(length) == eager.length
        if token is not None:
            current = torch.tensor([[token], [token]])

    # The expert over a whole padded cache equals the expert over its filled part.
    padded = _clone(eager)
    padded.key[:, :, :, eager.length :] = 7.0
    padded.value[:, :, :, eager.length :] = 7.0
    generated = torch.tensor([tokens, tokens])
    noise = torch.randn(2, 8, 2)
    span = padded.key.shape[3]
    positions, mask, _ = model._denoise_inputs(
        generated, inputs["input_ids"].shape[1], delta, span, torch.device("cpu")
    )
    # One step: the random tiny model amplifies float noise across steps.
    actual = model._denoise_loop(noise, positions, padded, mask, 1, span)
    expected = model.denoise(
        generated, inputs["input_ids"].shape[1], delta, eager, 1, noise
    )
    torch.testing.assert_close(actual, expected)


def test_grouped_attention_matches_sdpa_with_gqa():
    from sglang.multimodal_gen.runtime.models.vlas.alpamayo2 import _grouped_attention

    torch.manual_seed(0)
    q = torch.randn(2, 16, 5, 8)
    k, v = torch.randn(2, 4, 11, 8), torch.randn(2, 4, 11, 8)
    mask = torch.rand(2, 1, 5, 11) > 0.3
    mask[..., 0] = True
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=0.3, enable_gqa=True
    )
    torch.testing.assert_close(_grouped_attention(q, k, v, mask, 0.3), expected)
    row = mask[:1, :, :1]  # one mask row for every query
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=row, scale=0.3, enable_gqa=True
    )
    torch.testing.assert_close(_grouped_attention(q, k, v, row, 0.3), expected)


def test_cuda_graph_flag_falls_back_off_gpu(tiny):
    model, inputs = tiny
    config = Alpamayo2SamplingConfig(num_samples=2, num_inference_steps=2)
    noise = torch.randn(2, 8, 2)
    forced = torch.tensor([[40, FUTURE_START], [41, FUTURE_START]])
    history_xyz, history_rot = _straight_history()
    plain = model.predict(
        inputs, history_xyz, history_rot, config, noise=noise, forced_tokens=forced
    )
    model.use_cuda_graph = True
    try:
        flagged = model.predict(
            inputs, history_xyz, history_rot, config, noise=noise, forced_tokens=forced
        )
    finally:
        model.use_cuda_graph = False
    assert not model._graphs
    torch.testing.assert_close(flagged.actions, plain.actions)
