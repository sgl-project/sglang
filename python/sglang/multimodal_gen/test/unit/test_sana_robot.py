# SPDX-License-Identifier: Apache-2.0
"""SANA-Robot-AR: weight names, the episode memory, the streaming LTX-2 encoder and the request contract.

Agreement with the reference implementation (https://github.com/NVlabs/Sana/tree/robot) on the released
weights is checked outside CI; these tests guard the invariants that agreement rests on.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.sana_robot import (
    SanaRobotArchConfig,
    SanaRobotConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.sana_robot import (
    SanaRobotPipelineConfig,
    is_sana_robot_release,
)
from sglang.multimodal_gen.configs.pipeline_configs.sana_video2 import (
    SanaVideo2VAEConfig,
)
from sglang.multimodal_gen.configs.sample.sana_robot import SanaRobotSamplingParams
from sglang.multimodal_gen.runtime.models.dits.sana_robot import (
    SanaRobotTransformer,
    WindowGeometry,
    softmax_layer_indices,
)
from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae import AutoencoderKLLTX2Video
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sana_robot import (
    build_prompts,
    camera_frames,
    normalized_state,
    restored_actions,
)
from sglang.multimodal_gen.runtime.vla.sana_robot_session import (
    ChunkSession,
    SanaRobotEpisode,
    SoftmaxMemory,
    ViewStream,
)

VIEW = 64  # pixels; 2 x 2 latents per view
STATE_SLOTS = list(range(29, 46))
ACTION_SLOTS = list(range(36, 46))


def _tiny_transformer(seed: int = 0) -> SanaRobotTransformer:
    arch = SanaRobotArchConfig(
        hidden_size=96,
        depth=4,
        cross_attention_heads=4,
        in_channels=8,
        caption_channels=16,
        linear_head_dim=32,
        softmax_head_dim=48,
        attn_res_block_size=2,
    )
    torch.manual_seed(seed)
    model = SanaRobotTransformer(SanaRobotConfig(arch_config=arch))
    generator = torch.Generator().manual_seed(seed)
    for parameter in model.parameters():
        parameter.data.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    return model.eval()


def _fake_encode(frames: torch.Tensor, cache: dict | None) -> torch.Tensor:
    """A causal stand-in for the video VAE: one latent per 8 frames (the first frame alone), 2 x 2 latents."""
    views, _, length, height, width = frames.shape
    block = 1 if length == 1 else 8
    pooled = frames.reshape(
        views, 3, length // block, block, 2, height // 2, 2, width // 2
    )
    pooled = pooled.mean(dim=(3, 5, 7))
    return torch.cat([pooled, pooled.flip(1), pooled[:, :2]], dim=1)


def _episode(transformer, seed: int) -> SanaRobotEpisode:
    geometry = WindowGeometry([(2, 2), (2, 2)], [0, 2], 20.0, 4)
    generator = torch.Generator().manual_seed(seed)
    text = [
        torch.randn(5, transformer.hidden_size, generator=generator) for _ in range(3)
    ]
    session = ChunkSession(transformer, [text], geometry, 2, 5.0, 1.0, 1.0)
    return SanaRobotEpisode(
        session, ViewStream(_fake_encode), 16, torch.Generator().manual_seed(seed)
    )


def _call(episode: SanaRobotEpisode, seed: int):
    generator = torch.Generator().manual_seed(seed)
    frames = [
        torch.rand(3, episode.frames_per_call, VIEW, VIEW, generator=generator) * 2 - 1
        for _ in range(2)
    ]
    state = torch.zeros(1, 80)
    state[0, STATE_SLOTS] = torch.randn(len(STATE_SLOTS), generator=generator)
    state_mask = torch.zeros(1, 80, dtype=torch.bool)
    state_mask[:, STATE_SLOTS] = True
    action_mask = torch.zeros(1, 32, 80, dtype=torch.bool)
    action_mask[:, :, ACTION_SLOTS] = True
    return episode.step(frames, state, state_mask, action_mask)


def test_state_dict_keys_are_the_release_keys():
    """The released .pth loads without a name mapping; a renamed module would break the strict load."""
    model = _tiny_transformer()
    keys = set(model.state_dict())
    gdn, softmax = 0, softmax_layer_indices(4, 0.25)[0]
    for key in (
        "x_embedder.proj.weight",
        "t_block.1.weight",
        "y_embedder.y_proj.fc2.weight",
        "attention_y_norm.weight",
        "state_embed.proj.weight",
        "action_embed.proj.weight",
        "action_head.scale_shift_table",
        "attn_res.final_proj.weight",
        f"blocks.{gdn}.attn.A_log",
        f"blocks.{gdn}.attn.dt_bias",
        f"blocks.{gdn}.attn.gate_proj.weight",
        f"blocks.{gdn}.attn.o_norm.weight",
        f"blocks.{softmax}.attn.qkv.weight",
        f"blocks.{softmax}.cross_attn.kv_linear.weight",
        f"blocks.{softmax}.mlp.down_proj.weight",
        f"blocks.{softmax}.scale_shift_table",
    ):
        assert key in keys, key
    assert f"blocks.{softmax}.attn.A_log" not in keys


def test_softmax_layers_are_those_of_sana_video_2():
    assert softmax_layer_indices(32, 0.25) == [3, 7, 11, 15, 19, 23, 27, 31]


def test_memory_keeps_the_sink_and_the_last_committed_chunks():
    """A read holds the sink, the last ``window_chunks`` chunks, the observation and the window; a commit
    beyond the window drops the oldest kept chunk."""
    memory = SoftmaxMemory(
        [4, 4], chunk_frames=1, chunk_actions=32, window_chunks=1, vae_stride=8
    )
    layer = memory.add_layer()

    def write(value, mode, tokens):
        keys = torch.full((1, tokens, 1, 2), float(value))
        return layer.write(keys, keys, mode)

    memory.rope_tables = {
        "time": torch.ones(512, 1, dtype=torch.complex128),
        "spatial": torch.ones(8, 0, dtype=torch.complex128),
        "robot": torch.ones(512, 1, dtype=torch.complex128),
    }
    keys, _, phases = write(1, "sink", 8)
    memory.advance()
    assert keys.shape[1] == phases.shape[2] == 8
    for chunk in (2, 3):
        keys, _, phases = write(chunk, "commit", 8)
        assert keys[0, -8:, 0, 0].eq(chunk).all() and keys.shape[1] == phases.shape[2]
        memory.advance()
    keys, _, phases = write(7, "observation", 9)
    assert keys[0, :8, 0, 0].eq(1).all() and keys[0, 8:16, 0, 0].eq(3).all()
    assert keys.shape[1] == phases.shape[2] == 8 + 8 + 9
    keys, _, phases = write(9, "denoise", 8 + 32)
    assert keys.shape[1] == phases.shape[2] == 8 + 8 + 9 + 40
    assert keys[0, 16:25, 0, 0].eq(7).all()


def test_sessions_do_not_interfere():
    """Interleaving the calls of two episodes gives each the actions it gets alone: every session owns its
    memory, its video stream and its noise."""
    transformer = _tiny_transformer()
    alone = _episode(transformer, seed=1)
    expected = [_call(alone, seed=10 + call) for call in range(4)]
    first, second = _episode(transformer, seed=1), _episode(transformer, seed=2)
    for call in range(4):
        actions = _call(first, seed=10 + call)
        _call(second, seed=20 + call)
        assert torch.equal(actions, expected[call])
    assert expected[0].shape == (16, 80)
    assert (
        not expected[0][:, :36].any() and expected[0][:, ACTION_SLOTS].abs().sum() > 0
    )


def test_phase_memories_follow_the_chunk_clock():
    """A chunk every 16 control steps of 32-step chunks: two memories, each committing every other call."""
    episode = _episode(_tiny_transformer(), seed=3)
    assert episode.memory.phases == 2
    chunks = []
    for call in range(5):
        _call(episode, seed=call)
        chunks.append(episode.session.chunk)
    assert chunks == [0, 1, 1, 2, 2]
    assert episode.frames_per_call == 4


def _tiny_vae() -> AutoencoderKLLTX2Video:
    config = SanaVideo2VAEConfig()
    # The LTX-2.3 VAE with every width divided by 32 and one layer per block.
    config.update_model_arch(
        {
            "block_out_channels": [8, 16, 32, 32],
            "decoder_block_out_channels": [8, 16, 16, 32],
            "layers_per_block": [1, 1, 1, 1, 1],
            "decoder_layers_per_block": [1, 1, 1, 1, 1],
            "decoder_spatio_temporal_scaling": [True, True, True, True],
            "decoder_inject_noise": [False, False, False, False, False],
            "decoder_causal": False,
            "upsample_factor": [2, 2, 1, 2],
            "upsample_residual": [False, False, False, False],
            "upsample_type": [
                "spatiotemporal",
                "spatiotemporal",
                "temporal",
                "spatial",
            ],
            "downsample_type": [
                "spatial",
                "temporal",
                "spatiotemporal",
                "spatiotemporal",
            ],
            "latent_channels": 8,
            "timestep_conditioning": False,
        }
    )
    torch.manual_seed(0)
    return AutoencoderKLLTX2Video(config).eval()


def test_streaming_encoder_matches_the_whole_video():
    """The first frame alone, then 8 frames at a time on the carried cache, encodes the video as one pass."""
    vae = _tiny_vae()
    video = (
        torch.rand(1, 3, 17, VIEW, VIEW, generator=torch.Generator().manual_seed(0)) * 2
        - 1
    )
    with torch.no_grad():
        whole = vae.encoder(video, causal=True)
        cache: dict = {}
        streamed = torch.cat(
            [vae.encode_chunk(video[:, :, :1], cache)]
            + [
                vae.encode_chunk(video[:, :, 1 + 8 * k : 9 + 8 * k], cache)
                for k in range(2)
            ],
            dim=2,
        )
    assert streamed.shape == whole.shape == (1, 2 * 8, 3, 2, 2)
    torch.testing.assert_close(streamed, whole, rtol=1e-5, atol=1e-5)


def _release(tmp_path, weights: str = "sana_robot_ar_libero.pth"):
    meta = {
        "format": "sana_robot_zip_v1",
        "fps": 20.0,
        "embodiment": "single-arm Franka Panda robot with a parallel gripper",
        "action_mode": "robot_base_eef",
        "views": [
            {"name": "image", "slot": 0, "description": "front external camera"},
            {"name": "wrist_image", "slot": 2, "description": "wrist-mounted camera"},
        ],
        "state_slots": STATE_SLOTS,
        "action_slots": ACTION_SLOTS,
        "resize": "crop",
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    mask = [29 <= slot < 39 for slot in range(80)]
    normalization = {
        "center": [0.5 if used else 0.0 for used in mask],
        "scale": [2.0 if used else 1.0 for used in mask],
        "mask": mask,
    }
    (tmp_path / "normalization.json").write_text(json.dumps(normalization))
    (tmp_path / weights).write_bytes(b"")
    return tmp_path


def test_a_release_directory_is_detected_and_adopted(tmp_path):
    release = _release(tmp_path)
    assert is_sana_robot_release(str(release))
    config = SanaRobotPipelineConfig()
    config.adopt_release(release, str(release))
    assert config.image_keys == ("image", "wrist_image")
    assert config.view_slots == (0, 2)
    assert config.state_slots == tuple(STATE_SLOTS) and config.action_dim == 10
    assert config.action_horizon == 16 and config.default_num_inference_steps == 2
    assert config.recipe.view_sizes == ((256, 256), (256, 256))
    (release / "normalization.json").unlink()
    assert not is_sana_robot_release(str(release))


def test_an_unknown_release_is_rejected(tmp_path):
    release = _release(tmp_path, weights="other.pth")
    with pytest.raises(NotImplementedError):
        SanaRobotPipelineConfig().adopt_release(release, str(release))


def test_requests_name_every_camera_and_send_the_frames_of_a_call(tmp_path):
    config = SanaRobotPipelineConfig()
    config.adopt_release(_release(tmp_path), str(tmp_path))
    server_args = SimpleNamespace(
        pipeline_config=config, output_path=None, comfyui_mode=False
    )

    def params(**images):
        sp = SanaRobotSamplingParams(
            images=images, state=np.zeros(17, np.float32), observation={}, prompt="pick"
        )
        sp._adjust(server_args)
        return sp

    frames = np.zeros((4, 256, 256, 3), np.uint8)
    sp = params(image=frames, wrist_image=frames)
    assert sp.num_inference_steps == 2 and sp.seed == 0
    params(image=frames[0], wrist_image=frames[0])
    with pytest.raises(ValueError, match="wrist_image"):
        params(image=frames)
    with pytest.raises(ValueError, match="frames"):
        params(image=frames[:2], wrist_image=frames[:2])
    with pytest.raises(ValueError, match="frames"):
        params(image=frames, wrist_image=frames[:1])


def test_prompts_are_the_training_prompts():
    prompts = build_prompts(
        "a robot", "robot_base_eef", ["front camera", "wrist camera."], "pick it up."
    )
    assert len(prompts) == 3
    assert prompts[0] == (
        "Embodiment Type: a robot.\n"
        "Action Mode: robot_base_eef; end-effector targets are absolute future poses expressed in the robot "
        "base frame, joint targets are absolute future targets, and gripper targets are absolute future "
        "targets.\n"
        "Observation View: front camera.\n"
        "Instruction: pick it up."
    )
    assert prompts[2].endswith("targets.\nInstruction: pick it up.")
    assert (
        "Instruction"
        not in build_prompts("a robot", "joint_only", ["front camera"], None)[0]
    )


def test_frames_are_brought_to_the_view_size_as_in_training():
    frames = np.random.default_rng(0).integers(0, 256, (2, 120, 160, 3), dtype=np.uint8)
    video = camera_frames(frames, (64, 64), "crop")
    assert video.shape == (3, 2, 64, 64)
    levels = (video + 1) * 127.5
    torch.testing.assert_close(levels, levels.round(), rtol=0, atol=1e-4)
    same = camera_frames(frames[:, :64, :64], (64, 64), "crop")
    expected = (
        torch.from_numpy(frames[:, :64, :64]).permute(3, 0, 1, 2).float() / 127.5 - 1
    )
    torch.testing.assert_close(same, expected, rtol=0, atol=1e-6)


def test_state_and_actions_use_the_release_normalization(tmp_path):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sana_robot import (
        load_normalization,
    )

    normalization = load_normalization(_release(tmp_path) / "normalization.json")
    state = np.arange(17, dtype=np.float32)
    row = normalized_state(state, STATE_SLOTS, normalization, "cpu")
    assert row[0, 29].item() == pytest.approx((0 - 0.5) / 2) and row[0, 45].item() == 16
    assert not row[0, :29].any() and not row[0, 46:].any()
    actions = restored_actions(row.expand(3, -1), ACTION_SLOTS, normalization)
    np.testing.assert_allclose(actions[0], state[7:], rtol=1e-6)
    with pytest.raises(ValueError, match="17"):
        normalized_state(state[:3], STATE_SLOTS, normalization, "cpu")
