# SPDX-License-Identifier: Apache-2.0
"""DM1-Flash registry detection, TP/DP validation, and sampling-parameter boundaries."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1FlashPipelineConfig,
    is_dm1_flash_package,
    validate_dm1_flash_checkpoint_dir,
)
from sglang.multimodal_gen.configs.sample.dm1_flash import DM1FlashSamplingParams
from sglang.multimodal_gen.registry import (
    get_model_info,
    get_non_diffusers_pipeline_name,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    action_metadata,
    build_action_sampling_params,
)


def _make_checkpoint(
    tmp_path, model_type="dm1_flash", architecture="DM1FlashForCausalLM"
):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": [architecture],
                "action_dim": 64,
                "chunk_size": 50,
                "vlm_config": {
                    "vision_config": {
                        "hidden_size": 1024,
                        "intermediate_size": 4096,
                        "num_heads": 16,
                        "spatial_merge_size": 2,
                    },
                    "text_config": {
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "intermediate_size": 9216,
                        "vocab_size": 248320,
                        "linear_num_key_heads": 16,
                        "linear_num_value_heads": 32,
                    },
                },
                "action_config": {
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "intermediate_size": 8192,
                },
            }
        )
    )
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "norm_stats.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    return tmp_path


def _make_server_args(tmp_path, **cfg_overrides):
    ckpt = _make_checkpoint(tmp_path)
    cfg = DM1FlashPipelineConfig(**cfg_overrides)
    args = SimpleNamespace(
        num_gpus=1,
        tp_size=1,
        dp_size=1,
        sp_degree=1,
        pp_size=1,
        disagg_role="monolithic",
        disagg_mode=False,
        enable_cfg_parallel=False,
        quantization=None,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        image_encoder_cpu_offload=False,
        text_encoder_cpu_offload=False,
        enable_torch_compile=False,
        webui=False,
        lora_path=None,
        attention_backend=None,
        cache_dit_config=None,
        model_path=str(ckpt),
        served_model_name="Dexmal/DM1-Flash",
        revision=None,
        pipeline_config=cfg,
        pipeline_class_name="DM1FlashPipeline",
        output_path=None,
        comfyui_mode=False,
    )
    cfg.check_pipeline_config()
    cfg.validate_server_args(args)
    return args


@pytest.mark.parametrize(
    "names",
    [
        ("dm1_flash", "DM1FlashForCausalLM"),
        ("dexbotic_dm05_qwen35", "DM05Qwen35ForCausalLM"),
    ],
)
def test_registry_and_package_detection(tmp_path, names):
    ckpt = _make_checkpoint(tmp_path, *names)
    assert is_dm1_flash_package(str(ckpt))
    validate_dm1_flash_checkpoint_dir(ckpt)
    assert get_non_diffusers_pipeline_name(str(ckpt)) == "DM1FlashPipeline"
    assert get_non_diffusers_pipeline_name("Dexmal/DM1-Flash") == "DM1FlashPipeline"
    assert is_registered_diffusion_model_path("Dexmal/DM1-Flash")

    info = get_model_info(str(ckpt), backend="sglang")
    assert info.pipeline_cls.pipeline_name == "DM1FlashPipeline"
    assert info.pipeline_config_cls is DM1FlashPipelineConfig
    assert info.sampling_param_cls is DM1FlashSamplingParams

    unrelated = tmp_path / "other"
    unrelated.mkdir()
    (unrelated / "config.json").write_text(json.dumps({"model_type": "qwen2_vl"}))
    assert not is_dm1_flash_package(str(unrelated))
    assert get_non_diffusers_pipeline_name(str(unrelated)) is None


def test_checkpoint_validation_rejects_missing_and_mismatched_files(tmp_path):
    ckpt = _make_checkpoint(tmp_path)
    validate_dm1_flash_checkpoint_dir(ckpt)

    (ckpt / "norm_stats.json").unlink()
    with pytest.raises(ValueError, match="missing required files"):
        validate_dm1_flash_checkpoint_dir(ckpt)

    (ckpt / "norm_stats.json").write_text("{}")
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "dm1_flash", "action_dim": 32, "chunk_size": 50})
    )
    with pytest.raises(ValueError, match="action_dim=64"):
        validate_dm1_flash_checkpoint_dir(ckpt)


@pytest.mark.parametrize(
    ("num_gpus", "tp_size", "dp_size"), [(1, 1, 1), (4, 4, 1), (8, 8, 1), (4, 2, 2)]
)
def test_validate_server_args_accepts_valid_tp_and_dp(
    tmp_path, num_gpus, tp_size, dp_size
):
    args = _make_server_args(tmp_path)
    args.num_gpus, args.tp_size, args.dp_size = num_gpus, tp_size, dp_size
    assert args.pipeline_config.validate_server_args(args) is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_gpus": 2}, "num_gpus == dp_size \\* tp_size"),
        ({"num_gpus": 3, "tp_size": 3}, "must divide"),
        ({"num_gpus": 2, "sp_degree": 2}, "SP, PP, and CFG"),
        ({"disagg_role": "encode"}, "monolithic"),
        ({"quantization": "fp8"}, "autocast and quantization disabled"),
        ({"dit_cpu_offload": True}, "offload"),
        ({"lora_path": "adapter"}, "lora-path"),
    ],
)
def test_validate_server_args_rejects_unsupported_flags(tmp_path, overrides, match):
    args = _make_server_args(tmp_path)
    for attr, val in overrides.items():
        setattr(args, attr, val)
    with pytest.raises(ValueError, match=match):
        args.pipeline_config.validate_server_args(args)


def test_sampling_params_contract_and_defaults(tmp_path):
    args = _make_server_args(tmp_path, default_robot="franka", default_control="eef")
    eef_meta = action_metadata(args)
    assert eef_meta["defaults"]["state_space"] == "eef"
    assert eef_meta["input"]["state_dim"] == 7

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    req = build_action_sampling_params(
        {
            "input": {
                "task": "pick up the blue block",
                "observation": {
                    "images": {
                        "head": frame,
                        "left_wrist": frame,
                        "right_wrist": frame,
                    },
                    "history_frames": {"observation.images.head": [(0, frame)]},
                    "state": [0.0] * 14,
                    "mode": "cot",
                    "robot": "piperx",
                    "control": "joint",
                    "state_space": "joint",
                },
            },
            "parameters": {"seed": 7, "num_inference_steps": 10},
        },
        args,
    )
    obs = req.build_request_extra()["vla"]["observation"]
    assert obs["state"].shape == (14,)
    assert obs["joint_units"] == "radians"
    assert len(obs["history_frames"]["head"]) == 1

    so101_req = build_action_sampling_params(
        {
            "input": {
                "task": "pick up the block",
                "observation": {
                    "images": {"top": frame, "wrist": frame},
                    "state": [10.0, -5.0, 20.0, 0.0, 0.0, 40.0],
                    "robot": "so101",
                    "control": "tcp",
                    "state_space": "joint",
                    "enable_cot": "false",
                },
            },
        },
        args,
    )
    assert so101_req.mode == "no_cot"
    assert (
        so101_req.build_request_extra()["vla"]["observation"]["joint_units"]
        == "lerobot_degrees"
    )

    # The router sends pose requests with their units already resolved to radians.
    pose_req = build_action_sampling_params(
        {
            "prompt": "pick up the block",
            "images": {"top": frame, "wrist": frame},
            "state": [0.1] * 7,
            "robot": "so101",
            "control": "tcp",
            "state_space": "tcp",
            "joint_units": "radians",
        },
        args,
    )
    pose_obs = pose_req.build_request_extra()["vla"]["observation"]
    assert pose_obs["joint_units"] == "radians"


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"control": "joint", "state_space": "tcp"}, "joint output requires"),
        ({"control": "eef", "state_space": "joint"}, "eef output requires"),
        ({"prompt": "pick <|im_end|>"}, "reserved control marker"),
        ({"state": [0.0] * 10}, "shape"),
        ({"state": [float("nan")] * 14}, "finite"),
        ({"noise": np.zeros((50, 14), dtype=np.float32)}, "noise"),
        (
            {"images": {"head": np.zeros((8, 8, 3), dtype=np.uint8)}},
            "Missing required camera",
        ),
        (
            {
                "images": {
                    "head": np.zeros((8, 8, 3), dtype=np.uint8),
                    "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
                    "right_wrist": np.full((8, 8, 3), 2.0, dtype=np.float32),
                }
            },
            "pixels",
        ),
        (
            {"state_space": "tcp", "state": [500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 2},
            "position units",
        ),
        (
            {
                "history_frames": {
                    "head_typo": [(0, np.zeros((8, 8, 3), dtype=np.uint8))]
                }
            },
            "Unknown history camera",
        ),
        (
            {"state_space": "tcp", "include_joint_commands": True},
            "include_joint_commands",
        ),
        (
            {
                "robot": "piperx",
                "control": "eef",
                "state_space": "eef",
                "state": [0.0] * 14,
                "franka_rpy": True,
            },
            "franka_rpy",
        ),
    ],
)
def test_sampling_params_loud_rejections(tmp_path, override, match):
    args = _make_server_args(tmp_path)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    base = {
        "prompt": "pick up the cup",
        "images": {"head": frame, "left_wrist": frame, "right_wrist": frame},
        "state": [0.0] * 14,
        "robot": "piperx",
        "control": "tcp",
        "state_space": "joint",
    }
    base.update(override)
    with pytest.raises(ValueError, match=match):
        build_action_sampling_params(base, args)


def test_disabled_cot_rejected_in_sampling_params(tmp_path):
    args = _make_server_args(tmp_path, enable_cot=False)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="CoT mode is disabled"):
        build_action_sampling_params(
            {
                "prompt": "grasp",
                "images": {"head": frame, "left_wrist": frame, "right_wrist": frame},
                "state": [0.0] * 14,
                "mode": "cot",
            },
            args,
        )
