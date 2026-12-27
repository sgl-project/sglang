# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    DM1_FLASH_MODEL_TYPE,
    DM1_FLASH_ROBOTS,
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


def _make_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": DM1_FLASH_MODEL_TYPE,
                "architectures": ["DM05Qwen35ForCausalLM"],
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
        model_path=str(ckpt),
        served_model_name="Dexmal/DM1-Flash",
        revision=None,
        pipeline_config=cfg,
        pipeline_class_name="DM1FlashPipeline",
        output_path=None,
        comfyui_mode=False,
    )
    cfg.validate_server_args(args)
    return args


def test_registry_and_package_detection(tmp_path):
    ckpt = _make_checkpoint(tmp_path)
    assert is_dm1_flash_package(str(ckpt))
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
        json.dumps(
            {"model_type": DM1_FLASH_MODEL_TYPE, "action_dim": 32, "chunk_size": 50}
        )
    )
    with pytest.raises(ValueError, match="action_dim=64"):
        validate_dm1_flash_checkpoint_dir(ckpt)


@pytest.mark.parametrize(
    ("num_gpus", "tp_size", "dp_size"),
    [
        (1, 1, 1),
        (2, 2, 1),
        (4, 4, 1),
        (8, 8, 1),
        (4, 1, 4),
        (4, 2, 2),
    ],
)
def test_validate_server_args_accepts_valid_tp_and_dp(
    tmp_path, num_gpus, tp_size, dp_size
):
    args = _make_server_args(tmp_path)
    args.num_gpus = num_gpus
    args.tp_size = tp_size
    args.dp_size = dp_size
    assert args.pipeline_config.validate_server_args(args) is None
    assert args.num_gpus == args.dp_size * args.tp_size


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_gpus": 2}, "num_gpus == dp_size \\* tp_size"),
        ({"tp_size": 2}, "num_gpus == dp_size \\* tp_size"),
        ({"num_gpus": 3, "tp_size": 3}, "must divide"),
        ({"num_gpus": 6, "tp_size": 6}, "must divide"),
        ({"num_gpus": 32, "tp_size": 32}, "must divide"),
        ({"num_gpus": 2, "sp_degree": 2}, "SP, PP, and CFG"),
        ({"num_gpus": 2, "pp_size": 2}, "SP, PP, and CFG"),
        ({"num_gpus": 2, "tp_size": 2, "enable_cfg_parallel": True}, "SP, PP, and CFG"),
        ({"disagg_role": "encode"}, "monolithic"),
        ({"quantization": "fp8"}, "autocast and quantization disabled"),
        ({"dit_cpu_offload": True}, "offload"),
        ({"enable_torch_compile": True}, "offload"),
        ({"webui": True}, "offload"),
    ],
)
def test_validate_server_args_rejects_unsupported_flags(tmp_path, overrides, match):
    args = _make_server_args(tmp_path)
    for attr, val in overrides.items():
        setattr(args, attr, val)
    with pytest.raises(ValueError, match=match):
        args.pipeline_config.validate_server_args(args)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dit_precision": "fp16"}, "dit_precision"),
        ({"max_cot_tokens": 0}, "max_cot_tokens"),
        ({"default_robot": "unknown"}, "default_robot"),
        ({"default_control": "velocity"}, "default_control"),
        ({"max_sessions": 0}, "max_sessions"),
    ],
)
def test_pipeline_config_rejects_invalid_values(kwargs, match):
    cfg = DM1FlashPipelineConfig(**kwargs)
    with pytest.raises(ValueError, match=match):
        cfg.check_pipeline_config()


def test_action_metadata_and_sampling_params_contract(tmp_path):
    args = _make_server_args(tmp_path, default_robot="piperx", default_control="tcp")
    meta = action_metadata(args)
    assert meta["policy_family"] == "dm1_flash"
    assert meta["input"]["image_keys"] == ["head", "left_wrist", "right_wrist"]
    assert meta["input"]["state_dim"] == 14
    assert meta["input"]["supported_robots"] == list(DM1_FLASH_ROBOTS)
    assert meta["output"]["action_horizon"] == 50
    assert meta["output"]["padded_action_dim"] == 64
    assert meta["capabilities"]["dexinf_http_api"] is True
    assert meta["defaults"]["state_space"] == "joint"

    eef_args = _make_server_args(
        tmp_path, default_robot="franka", default_control="eef"
    )
    eef_meta = action_metadata(eef_args)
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
    assert req.mode == "cot"
    assert req.robot == "piperx"
    assert req.control == "joint"
    assert req.seed == 7
    obs = req.build_request_extra()["vla"]["observation"]
    assert obs["prompt"] == "pick up the blue block"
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
                },
            },
        },
        args,
    )
    so101_obs = so101_req.build_request_extra()["vla"]["observation"]
    assert so101_obs["joint_units"] == "lerobot_degrees"

    cot_str_false = build_action_sampling_params(
        {
            "input": {
                "task": "pick up the block",
                "observation": {
                    "images": {
                        "head": frame,
                        "left_wrist": frame,
                        "right_wrist": frame,
                    },
                    "state": [0.0] * 14,
                    "enable_cot": "false",
                    "include_joint_commands": "false",
                    "include_ik_diagnostics": "false",
                    "include_history_diagnostics": "false",
                    "so101_eef_joint": "false",
                    "history_steps": [0, 30],
                },
            }
        },
        args,
    )
    assert cot_str_false.mode == "no_cot"
    str_obs = cot_str_false.build_request_extra()["vla"]["observation"]
    assert str_obs["include_joint_commands"] is False
    assert str_obs["include_ik_diagnostics"] is False
    assert str_obs["include_history_diagnostics"] is False
    assert str_obs["so101_eef_joint"] is False
    assert str_obs["history_steps"] == [0, 30]


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"mode": "bad"}, "DM1-Flash mode"),
        ({"robot": "bad"}, "Unknown DM1-Flash robot"),
        ({"control": "joint", "state_space": "tcp"}, "joint output requires"),
        ({"control": "eef", "state_space": "joint"}, "eef output requires"),
        ({"prompt": "   "}, "nonempty task"),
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
        ({"num_inference_steps": 101}, "num_inference_steps"),
        (
            {
                "state_space": "tcp",
                "state": [500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 2,
            },
            "position units",
        ),
        ({"current_action_step": None}, "current_action_step"),
        ({"history_frames": {"head": ["not-a-pair"]}}, "pairs"),
        (
            {
                "history_frames": {
                    "head_typo": [(0, np.zeros((8, 8, 3), dtype=np.uint8))]
                }
            },
            "Unknown history camera",
        ),
        ({"yam_joint_values": [0.0] * 14}, "yam"),
        ({"prompt": "none"}, "nonempty instruction"),
        (
            {
                "state_space": "tcp",
                "include_joint_commands": True,
            },
            "include_joint_commands",
        ),
        (
            {
                "robot": "franka",
                "control": "tcp",
                "state_space": "joint",
                "state": [0.0] * 8,
                "images": {
                    "camera1": np.zeros((8, 8, 3), dtype=np.uint8),
                    "camera2": np.zeros((8, 8, 3), dtype=np.uint8),
                    "wrist": np.zeros((8, 8, 3), dtype=np.uint8),
                },
                "franka_rpy": True,
            },
            "franka_rpy",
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
        ({"history_steps": ["a"]}, "history_steps"),
        ({"history_steps": 5}, "history_steps"),
        ({"history_steps": [None]}, "history_steps"),
        ({"include_ik_diagnostics": "maybe"}, "include_ik_diagnostics"),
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
