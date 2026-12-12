# SPDX-License-Identifier: Apache-2.0

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.multimodal_gen.configs.pipeline_configs import RDT2PipelineConfig
from sglang.multimodal_gen.configs.sample import RDT2SamplingParams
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

# config.json of robotics-diffusion-transformer/RDT2-FM.
RELEASE_EXPERT = {
    "act_adaptor": "mlp3x_silu",
    "act_pos_emb_config": [["action", 24], ["register", 4]],
    "action_dim": 20,
    "img_pos_emb_config": None,
    "img_token_dim": 2176,
    "lang_pos_emb_config": None,
    "lang_token_dim": None,
    "max_img_len": None,
    "max_lang_len": None,
    "noise_scheduler": {"num_inference_timesteps": 5},
    "pred_horizon": 24,
    "rdt": {
        "depth": 14,
        "ffn_dim_multiplier": None,
        "hidden_size": 1024,
        "multiple_of": 256,
        "norm_eps": 1e-05,
        "num_heads": 8,
        "num_kv_heads": 4,
        "num_register_tokens": 4,
        "use_flash_attn": True,
    },
    "selected_layers": list(range(14)),
    "state_adaptor": "mlp3x_silu",
    "state_dim": 20,
}
ROBOTWIN_CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]


@pytest.fixture(autouse=True)
def word_tokenizer(monkeypatch):
    """One token per word stands in for the Qwen tokenizer; no Hub access."""
    from sglang.multimodal_gen.configs.sample import rdt2

    monkeypatch.setattr(
        rdt2,
        "_tokenizer",
        lambda path, revision: lambda text: {"input_ids": text.split()},
    )


def server_args(model_path, config=None, **overrides):
    args = SimpleNamespace(
        num_gpus=1,
        disagg_role="monolithic",
        enable_cfg_parallel=False,
        tp_size=1,
        sp_degree=1,
        pp_size=1,
        dp_size=1,
        quantization=None,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        image_encoder_cpu_offload=False,
        text_encoder_cpu_offload=False,
        enable_torch_compile=False,
        model_path=str(model_path),
        served_model_name="test",
        revision=None,
        pipeline_config=config or RDT2PipelineConfig(),
        pipeline_class_name="RDT2Pipeline",
        output_path=None,
        comfyui_mode=False,
        component_paths={},
        component_weights_paths={},
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    args.pipeline_config.validate_server_args(args)
    return args


def write_expert(folder, **changes):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({**RELEASE_EXPERT, **changes}))


def robotwin_package(root):
    """A full fine-tune: Qwen2.5-VL weights at the root, the expert under fm/."""
    (root / "config.json").write_text('{"model_type": "qwen2_5_vl"}')
    write_expert(root / "fm", action_dim=14, state_dim=14)
    return RDT2PipelineConfig(
        image_keys=ROBOTWIN_CAMERAS, normalizer_path="robotwin_normalizer.pt"
    )


def test_release_contract_comes_from_the_expert_config(tmp_path):
    write_expert(tmp_path)
    args = server_args(tmp_path)
    config = args.pipeline_config
    assert get_non_diffusers_pipeline_name(str(tmp_path)) == "RDT2Pipeline"
    assert (config.expert_subdir, config.num_backbone_layers) == ("", 14)
    metadata = action_metadata(args)
    assert metadata["input"] == {
        "state_dim": 20,
        "state_normalized": False,
        "image_keys": ["left_stereo", "right_stereo"],
        "required_image_count": 2,
        "image_size": [384, 384],
    }
    assert metadata["output"]["action_horizon"] == 24
    assert metadata["output"]["action_dim"] == 20
    assert metadata["output"]["normalized"] is False
    assert metadata["defaults"] == {"num_inference_steps": 5}


def test_fine_tune_layout_is_configured_without_code(tmp_path):
    config = robotwin_package(tmp_path)
    args = server_args(tmp_path, config)
    assert is_registered_diffusion_model_path(str(tmp_path))
    assert config.expert_subdir == "fm"
    metadata = action_metadata(args)
    assert metadata["input"]["image_keys"] == ROBOTWIN_CAMERAS
    assert metadata["input"]["state_dim"] == metadata["output"]["action_dim"] == 14
    frame = np.zeros((384, 384, 3), np.uint8)
    request = build_action_sampling_params(
        {
            "input": {
                "task": "lift",
                "observation": {
                    **{f"observation.images.{k}": frame for k in ROBOTWIN_CAMERAS},
                    "state": np.arange(14),
                    "noise": np.zeros((24, 14)),
                },
            },
            "runtime": {"cuda_graph": False},
        },
        args,
    )
    extra = request.build_request_extra()["vla"]
    assert list(extra["observation"]["images"]) == ROBOTWIN_CAMERAS
    np.testing.assert_array_equal(extra["observation"]["state"], np.arange(14))
    assert extra["options"]["enable_cuda_graph"] is False


def test_hub_release_resolves_offline_and_reads_its_config(tmp_path, monkeypatch):
    from huggingface_hub import constants

    model = "robotics-diffusion-transformer/RDT2-FM"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert get_non_diffusers_pipeline_name(model) == "RDT2Pipeline"
    info = get_model_info(model, backend="sglang")
    assert info.pipeline_config_cls is RDT2PipelineConfig
    assert info.sampling_param_cls is RDT2SamplingParams
    assert get_pipeline_config_classes("RDT2Pipeline") == (
        RDT2PipelineConfig,
        RDT2SamplingParams,
    )
    write_expert(tmp_path / "snapshot")
    downloads = []

    def download(repo, filename, *, revision):
        downloads.append((repo, filename, revision))
        return str(tmp_path / "snapshot" / filename)

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils.hf_hub_download",
        download,
    )
    server_args(model, revision="v1")
    assert downloads == [(model, "config.json", "v1")]


@pytest.mark.parametrize(
    "expert",
    [None, {"action_dim": 20}, {k: v for k, v in RELEASE_EXPERT.items() if k != "rdt"}],
)
def test_unrelated_checkpoints_are_not_detected(tmp_path, expert):
    # A plain Qwen2.5-VL checkpoint, optionally with an unrelated fm/ config.
    (tmp_path / "config.json").write_text('{"model_type": "qwen2_5_vl"}')
    if expert is not None:
        (tmp_path / "fm").mkdir()
        (tmp_path / "fm" / "config.json").write_text(json.dumps(expert))
    assert get_non_diffusers_pipeline_name(str(tmp_path)) is None
    assert not is_registered_diffusion_model_path(str(tmp_path))


@pytest.mark.parametrize(
    "change",
    [
        {"img_pos_emb_config": [["image", [1, 2, -729]]]},
        {"selected_layers": [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 1, 3]},
        {"selected_layers": list(range(13))},
        {"act_adaptor": "linear"},
        {"act_pos_emb_config": [["action", 24]]},
    ],
)
def test_rejects_experts_the_runtime_cannot_express(tmp_path, change):
    write_expert(tmp_path, **change)
    with pytest.raises(ValueError, match="Unsupported RDT2 expert"):
        server_args(tmp_path)


@pytest.mark.parametrize(
    "override",
    [
        {"tp_size": 2},
        {"num_gpus": 2},
        {"disagg_role": "denoiser"},
        {"quantization": "fp8"},
        {"dit_cpu_offload": True},
        {"enable_torch_compile": True},
    ],
)
def test_rejects_unsupported_deployments(tmp_path, override):
    write_expert(tmp_path)
    with pytest.raises(ValueError, match="RDT2"):
        server_args(tmp_path, **override)


def test_precision_from_pipeline_args(tmp_path):
    from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser

    write_expert(tmp_path)
    args = server_args(tmp_path)
    assert action_metadata(args)["runtime"]["materialize_dtype"] == "bf16"
    parser = FlexibleArgumentParser()
    RDT2PipelineConfig.add_cli_args(parser)
    precision = parser.parse_args(["--dit-precision", "fp32"]).dit_precision
    args.pipeline_config.update_config_from_dict({"dit_precision": precision})
    args.pipeline_config.validate_server_args(args)
    assert action_metadata(args)["runtime"]["materialize_dtype"] == "fp32"


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"images": {"left_stereo": np.zeros((384, 384, 3), np.uint8)}}, "every"),
        ({"images": {"wrist": np.zeros((384, 384, 3), np.uint8)}}, "Unknown"),
        ({"images": {"left_stereo": np.zeros((224, 224, 3), np.uint8)}}, "shape"),
        ({"images": {"left_stereo": np.full((384, 384, 3), 0.5)}}, "integers"),
        ({"state": np.zeros(14)}, "state"),
        ({"state": None}, "state"),
        ({"noise": np.zeros((24, 14))}, "noise"),
        ({"noise": np.full((24, 20), np.nan)}, "finite"),
        ({"prompt": " "}, "prompt"),
        # The release never truncates; an unbounded prompt would also capture
        # a new action graph per length.
        ({"prompt": "pick " * 129}, "limited to 128 tokens, got 129"),
        ({"seed": [1, 2]}, "seed"),
        # Each step count unrolls into its own loop; bound client choices.
        ({"num_inference_steps": 51}, "at most 50"),
    ],
)
def test_invalid_observation(tmp_path, override, match):
    write_expert(tmp_path)
    args = server_args(tmp_path)
    frame = np.zeros((384, 384, 3), np.uint8)
    observation = {
        "images": {"left_stereo": frame, "right_stereo": frame},
        "state": np.zeros(20),
        "prompt": "pick",
    }
    if "images" in override and match != "every":
        override["images"] = {"right_stereo": frame, **override["images"]}
    observation.update(override)
    with pytest.raises(ValueError, match=match):
        build_action_sampling_params(observation, args)


def test_channel_first_frames_and_defaults(tmp_path):
    write_expert(tmp_path)
    args = server_args(tmp_path)
    frame = np.arange(3 * 384 * 384, dtype=np.int64).reshape(3, 384, 384) % 256
    request = build_action_sampling_params(
        {
            "observation.images.left_stereo": frame,
            "observation.images.right_stereo": frame,
            "observation.state": [0] * 20,
            "task": "pick",
        },
        args,
    )
    assert request.num_inference_steps == 5
    images = request.build_request_extra()["vla"]["observation"]["images"]
    assert images["left_stereo"].dtype == np.uint8
    np.testing.assert_array_equal(images["left_stereo"], np.moveaxis(frame, 0, -1))


def test_hub_errors_other_than_a_missing_file_surface(tmp_path, monkeypatch):
    from huggingface_hub.errors import EntryNotFoundError

    write_expert(tmp_path / "fm")
    calls = []

    def missing_root(repo, filename, *, revision):
        calls.append(filename)
        if filename == "config.json":
            raise EntryNotFoundError("no root config")
        return str(tmp_path / filename)

    target = "sglang.multimodal_gen.runtime.utils.hf_diffusers_utils.hf_hub_download"
    monkeypatch.setattr(target, missing_root)
    args = server_args("org/fine-tune")
    assert args.pipeline_config.expert_subdir == "fm"
    assert calls == ["config.json", "fm/config.json"]

    def unauthorized(repo, filename, *, revision):
        raise PermissionError("401 for org/fine-tune")

    monkeypatch.setattr(target, unauthorized)
    with pytest.raises(PermissionError, match="401"):
        server_args("org/fine-tune")


def parse_server_args(argv, monkeypatch):
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    parser = FlexibleArgumentParser()
    ServerArgs.add_cli_args(parser)
    monkeypatch.setattr(sys, "argv", ["sglang", *argv])
    parsed, unknown = parser.parse_known_args(argv)
    with mock_cuda_platform():
        return ServerArgs.from_cli_args(parsed, unknown)


def test_cli_normalizer_flag_is_rejected_and_config_file_is_read(tmp_path, monkeypatch):
    package = tmp_path / "rdt2"
    write_expert(package)
    # A .pt component path becomes a weights override, which nothing reads.
    with pytest.raises(ValueError, match="normalizer_path"):
        parse_server_args(
            [
                "--model-path",
                str(package),
                "--component-paths.normalizer",
                str(tmp_path / "stats.pt"),
            ],
            monkeypatch,
        )
    config = tmp_path / "rdt2.json"
    config.write_text(json.dumps({"normalizer_path": "stats.pt"}))
    args = parse_server_args(
        ["--model-path", str(package), "--pipeline-config-path", str(config)],
        monkeypatch,
    )
    assert isinstance(args.pipeline_config, RDT2PipelineConfig)
    assert args.pipeline_config.normalizer_path == "stats.pt"
