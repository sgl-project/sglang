# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.kernels import PlatformInfo
from sglang.multimodal_gen.configs.pipeline_configs import LingBotVLA2PipelineConfig
from sglang.multimodal_gen.configs.sample import LingBotVLA2SamplingParams
from sglang.multimodal_gen.registry import (
    get_model_info,
    get_non_diffusers_pipeline_name,
    get_pipeline_config_classes,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    action_metadata,
    build_action_sampling_params,
)


def make_server(tmp_path, normalized=False):
    weights = tmp_path
    if not normalized:
        weights = tmp_path / "checkpoints/global_step_50000/hf_ckpt"
        weights.mkdir(parents=True)
        (tmp_path / "lingbotvla_cli.yaml").write_text(
            "model: {config_key: LingbotVLAV2Config}\n"
            "data: {cameras: [camera_top, camera_wrist_left, camera_wrist_right], img_size: 256}\n"
            "train: {chunk_size: 50, max_action_dim: 55, max_state_dim: 55}\n"
        )
    (weights / "config.json").write_text('{"vlm_family":"qwen3_vl"}')
    index = {
        "weight_map": {
            "model.action_in_proj.weight": "shard.safetensors",
            "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.shared_expert.up_proj.weight": "shard.safetensors",
            "model.qwenvl_with_expert.qwenvl.model.visual.patch_embed.proj.weight": "shard.safetensors",
        }
    }
    (weights / "model.safetensors.index.json").write_text(json.dumps(index))
    config = LingBotVLA2PipelineConfig()
    args = SimpleNamespace(
        num_gpus=1,
        model_path=str(tmp_path),
        served_model_name="test",
        revision=None,
        pipeline_config=config,
        pipeline_class_name="LingBotVLA2Pipeline",
        output_path=None,
        comfyui_mode=False,
    )
    config.validate_server_args(args)
    return args


@pytest.mark.parametrize(
    "normalized, arch, graph_available",
    [(False, (7, 5), True), (True, (7, 5), False), (True, (8, 0), True)],
)
def test_model_and_request_contract(
    tmp_path, monkeypatch, normalized, arch, graph_available
):
    monkeypatch.setattr(PlatformInfo, "detect", lambda: PlatformInfo("cuda", *arch))
    args = make_server(tmp_path, normalized)
    assert get_non_diffusers_pipeline_name(args.model_path) == "LingBotVLA2Pipeline"
    metadata = action_metadata(args)
    assert metadata["capabilities"]["cuda_graph"] is True
    args.pipeline_config.enable_action_cuda_graph = False
    assert action_metadata(args)["capabilities"]["cuda_graph"] is False
    args.pipeline_config.enable_action_cuda_graph = True
    args.pipeline_config.dit_precision = "fp32"
    assert action_metadata(args)["capabilities"]["cuda_graph"] is graph_available
    args.pipeline_config.dit_precision = "bf16"
    args.pipeline_config.prefix_cuda_graph_max_entries = 0
    assert action_metadata(args)["capabilities"]["cuda_graph"] is graph_available
    args.pipeline_config.action_cuda_graph_max_entries = 0
    assert action_metadata(args)["capabilities"]["cuda_graph"] is False
    args.pipeline_config.prefix_cuda_graph_max_entries = 2
    assert action_metadata(args)["capabilities"]["cuda_graph"] is True
    args.pipeline_config.dit_precision = "fp32"
    assert action_metadata(args)["capabilities"]["cuda_graph"] is False
    width = 55 if normalized else 14
    camera = "camera_top" if normalized else "cam_high"
    assert metadata["input"]["image_keys"][0] == camera
    assert metadata["input"]["state_dim"] == width
    assert metadata["output"]["action_dim"] == width
    assert metadata["output"]["padded_action_dim"] == 55
    assert metadata["output"]["normalized"] is normalized
    pixels = np.ones((5, 7, 3), dtype=np.uint8)
    noise = np.zeros((50, 55), dtype=np.float32)
    req = build_action_sampling_params(
        {
            **{
                "observation.images." + view: pixels
                for view in metadata["input"]["image_keys"]
            },
            "observation.state": [0] * width,
            "task": "pick",
            "noise": noise,
            "seed": 67,
            "num_inference_steps": 4,
            "runtime": {"allow_dynamic_batching": True},
        },
        args,
    )
    assert (req.seed, req.num_inference_steps) == (67, 4)
    assert req.quality == "lossless"
    assert req.allow_dynamic_batching is True
    obs = req.build_request_extra()["vla"]["observation"]
    assert obs["prompt"] == "pick"
    np.testing.assert_array_equal(obs["images"][camera], pixels)
    np.testing.assert_array_equal(obs["noise"], noise)


@pytest.mark.parametrize("openpi", [False, True])
def test_robotwin_request_options(tmp_path, openpi):
    args = make_server(tmp_path, normalized=False)
    observation = {
        "task": "lift",
        "images": {
            k: np.zeros((4, 4, 3), np.uint8) for k in args.pipeline_config.image_keys
        },
        "state": [0] * 14,
    }
    payload = (
        {**observation, "enable_cuda_graph": False, "quality": "high"}
        if openpi
        else {
            "input": observation,
            "runtime": {"cuda_graph": False},
            "parameters": {"quality": "high"},
        }
    )
    req = build_action_sampling_params(payload, args)
    assert req.quality == "high"
    assert req.build_request_extra()["vla"]["options"]["enable_cuda_graph"] is False


@pytest.mark.parametrize(
    "model", ["robbyant/lingbot-vla-v2-6b", "robbyant/lingbot-vla-v2-6b-robotwin"]
)
def test_registered_hub_models_resolve_offline(tmp_path, monkeypatch, model):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert is_registered_diffusion_model_path(model)
    assert get_non_diffusers_pipeline_name(model) == "LingBotVLA2Pipeline"
    info = get_model_info(model, backend="sglang")
    assert get_pipeline_config_classes(info.pipeline_cls.pipeline_name) == (
        LingBotVLA2PipelineConfig,
        LingBotVLA2SamplingParams,
    )
    assert info.pipeline_config_cls is LingBotVLA2PipelineConfig
    assert info.sampling_param_cls is LingBotVLA2SamplingParams


@pytest.mark.parametrize("revision", [None, "release"])
@pytest.mark.parametrize("robotwin", [False, True])
def test_hub_policy_respects_server_revision(tmp_path, monkeypatch, robotwin, revision):
    args = make_server(tmp_path, normalized=not robotwin)
    args.model_path = "robbyant/lingbot-vla-v2-6b" + ("-robotwin" if robotwin else "")
    args.revision = revision
    downloads = []

    def download(repo, filename, *, revision):
        downloads.append((repo, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils.hf_hub_download",
        download,
    )
    args.pipeline_config.validate_server_args(args)
    assert args.revision == revision
    assert downloads == (
        [(args.model_path, "lingbotvla_cli.yaml", revision)] if robotwin else []
    )


@pytest.mark.parametrize("config", [{"type": "lingbot_vla"}, ["lingbot_vla_v2"], {}])
def test_unrelated_checkpoints(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert get_non_diffusers_pipeline_name(str(tmp_path)) is None


def test_unrelated_qwen_weights(tmp_path):
    (tmp_path / "config.json").write_text('{"vlm_family":"qwen3_vl"}')
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"model.action_in_proj.weight":"shard.safetensors"}}'
    )
    assert not is_registered_diffusion_model_path(str(tmp_path))
    assert get_non_diffusers_pipeline_name(str(tmp_path)) is None


def test_base_rejects_robot_units(tmp_path):
    args = make_server(tmp_path, normalized=True)
    args.pipeline_config.inputs_normalized = False
    with pytest.raises(ValueError, match="inputs_normalized"):
        args.pipeline_config.validate_server_args(args)


@pytest.mark.parametrize(
    "override",
    [
        {"data_name": "another_robot"},
        {"norm_stats_file": "custom-calibration.json"},
        {"joints": [{"arm.position": 14}, {"effector.position": 2}]},
        {"norm_type": [{"arm.position": "meanstd"}, {"effector.position": "meanstd"}]},
    ],
)
def test_rejects_incompatible_robot_calibration(tmp_path, override):
    import yaml

    args = make_server(tmp_path)
    recipe = tmp_path / "lingbotvla_cli.yaml"
    training = yaml.safe_load(recipe.read_text())
    training["data"].update(override)
    recipe.write_text(yaml.safe_dump(training))
    with pytest.raises(ValueError, match="RoboTwin"):
        args.pipeline_config.validate_server_args(args)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"images": {}}, "camera"),
        ({"images": {"cam_high": np.zeros((2, 4))}}, "RGB"),
        ({"images": {"cam_high": np.full((2, 4, 3), 1.1)}}, "pixels"),
        ({"state": [0] * 55}, "state"),
        ({"noise": np.zeros((50, 14))}, "noise"),
        ({"noise": np.full((50, 55), np.inf)}, "finite"),
        ({"prompt": " "}, "prompt"),
        ({"seed": [1, 2]}, "seed"),
        ({"num_inference_steps": 0}, "num_inference_steps"),
        ({"quality": "fast"}, "quality"),
        ({"quality": []}, "quality"),
    ],
)
def test_invalid_observation(tmp_path, override, match):
    args = make_server(tmp_path)
    observation = {
        "images": {"cam_high": np.zeros((8, 4, 3), dtype=np.uint8)},
        "state": np.zeros(14),
        "prompt": "pick",
    }
    observation.update(override)
    with pytest.raises(ValueError, match=match):
        build_action_sampling_params(observation, args)


def test_precision_from_pipeline_args(tmp_path):
    from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser

    args = make_server(tmp_path)
    assert action_metadata(args)["runtime"] == {
        "materialize_dtype": "bf16",
        "enable_autocast": False,
    }
    parser = FlexibleArgumentParser()
    LingBotVLA2PipelineConfig.add_cli_args(parser)
    precision = parser.parse_args(["--dit-precision", "fp32"]).dit_precision
    args.pipeline_config.update_config_from_dict({"dit_precision": precision})
    args.pipeline_config.validate_server_args(args)
    assert action_metadata(args)["runtime"]["materialize_dtype"] == "fp32"
    assert action_metadata(args)["output"]["dtype"] == "float32"


def test_rejects_multi_gpu(tmp_path):
    args = make_server(tmp_path)
    args.tp_size = 2
    with pytest.raises(ValueError, match="one GPU"):
        args.pipeline_config.validate_server_args(args)


@pytest.mark.parametrize(
    ("field", "default"),
    [("action_cuda_graph_max_entries", 8), ("prefix_cuda_graph_max_entries", 2)],
)
def test_graph_cache_capacity(tmp_path, field, default):
    args = make_server(tmp_path)
    config = args.pipeline_config
    assert getattr(config, field) == default
    for capacity in (0, 3):
        config.update_pipeline_config({field: capacity})
        config.validate_server_args(args)
        assert getattr(config, field) == capacity
    config.update_pipeline_config({field: -1})
    with pytest.raises(ValueError, match=field):
        config.validate_server_args(args)


def test_normalized_chw_float_camera_preserves_pixel_values(tmp_path):
    args = make_server(tmp_path, normalized=True)
    pixels = np.full((3, 7, 4), 0.12345, dtype=np.float32)
    req = build_action_sampling_params(
        {
            "input": {
                "task": "place",
                "observation": {
                    "images": {"camera_top": pixels},
                    "state": np.zeros(55),
                },
            }
        },
        args,
    )
    frame = req.build_request_extra()["vla"]["observation"]["images"]["camera_top"]
    assert frame.shape == (7, 4, 3)
    np.testing.assert_array_equal(frame, np.moveaxis(pixels, 0, -1))


@pytest.mark.parametrize("location", ["absolute", "cwd", "symlink"])
def test_raw_robotwin_root_and_nested_weights_share_a_contract(
    tmp_path, monkeypatch, location
):
    args = make_server(tmp_path)
    expected = action_metadata(args)
    weights = tmp_path / "checkpoints/global_step_50000/hf_ckpt"
    if location == "cwd":
        monkeypatch.chdir(weights)
        args.model_path = "."
    elif location == "symlink":
        link = tmp_path / "current"
        link.symlink_to(weights, target_is_directory=True)
        args.model_path = str(link)
    else:
        args.model_path = str(weights)
    args.pipeline_config = LingBotVLA2PipelineConfig()
    assert is_registered_diffusion_model_path(args.model_path)
    assert (
        get_model_info(args.model_path, backend="sglang").pipeline_config_cls
        is LingBotVLA2PipelineConfig
    )
    assert get_non_diffusers_pipeline_name(args.model_path) == "LingBotVLA2Pipeline"
    args.pipeline_config.validate_server_args(args)
    assert action_metadata(args)["input"] == expected["input"]
    assert args.pipeline_config.inputs_normalized is False
