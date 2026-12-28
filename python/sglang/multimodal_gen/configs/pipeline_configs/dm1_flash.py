# SPDX-License-Identifier: Apache-2.0
"""Serving contract for Dexmal DM1-Flash vision-language-action policies."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType

DM1_FLASH_HF_PATHS = ["Dexmal/DM1-Flash"]
# The first checkpoint release used the second name.
DM1_FLASH_MODEL_TYPES = ("dm1_flash", "dexbotic_dm05_qwen35")
DM1_FLASH_MODES = ("no_cot", "cot")
DM1_FLASH_CONTROLS = ("tcp", "joint", "eef")
DM1_FLASH_MAX_INFERENCE_STEPS = 100
DM1_FLASH_SO101_NEXARM_CALIBRATION_SHA256 = (
    "106a649b7b619468bd83195fb19d880659188f3b72bb26f1682a021258156708"
)
DM1_FLASH_SO101_MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
DM1_FLASH_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "norm_stats.json",
    "tokenizer.json",
)
_THREE_CAMERAS = ("head", "left_wrist", "right_wrist")
DM1_FLASH_ROBOT_CAMERAS: dict[str, tuple[str, ...]] = {
    "dosw1": _THREE_CAMERAS,
    "aloha": _THREE_CAMERAS,
    "yam": _THREE_CAMERAS,
    "nexarm": ("left", "right", "top", "wrist"),
    "franka": ("camera1", "camera2", "wrist"),
    "so101_nexarm": _THREE_CAMERAS,
    "so101": ("top", "wrist"),
    "arx5": _THREE_CAMERAS,
    "piperx": _THREE_CAMERAS,
}
DM1_FLASH_ROBOTS = tuple(DM1_FLASH_ROBOT_CAMERAS)
_SINGLE_ARM_ROBOTS = frozenset(("nexarm", "franka", "so101"))


def dm1_flash_robot_cameras(robot: str) -> tuple[str, ...]:
    if robot not in DM1_FLASH_ROBOT_CAMERAS:
        raise ValueError(f"Unknown DM1-Flash robot: {robot!r}")
    return DM1_FLASH_ROBOT_CAMERAS[robot]


def dm1_flash_robot_width(robot: str, space: str) -> int:
    if robot not in DM1_FLASH_ROBOT_CAMERAS:
        raise ValueError(f"Unknown DM1-Flash robot: {robot!r}")
    if space == "joint":
        if robot in ("nexarm", "so101"):
            return 6
        if robot == "franka":
            return 8
        if robot == "so101_nexarm":
            return 12
        return 14
    return 7 if robot in _SINGLE_ARM_ROBOTS else 14


def dm1_flash_is_dual_arm(robot: str) -> bool:
    return robot not in _SINGLE_ARM_ROBOTS


def dm1_flash_validate_so101_calibration(
    calibration: Any,
) -> dict[str, Any] | None:
    if calibration is None:
        return None
    if not isinstance(calibration, dict):
        raise ValueError("Invalid SO101 calibration object")
    for motor in DM1_FLASH_SO101_MOTORS:
        row = calibration.get(motor)
        if not isinstance(row, dict):
            raise ValueError(f"Incomplete SO101 calibration for {motor}")
        rmin, rmax, drive = (
            row.get("range_min"),
            row.get("range_max"),
            row.get("drive_mode"),
        )
        if (
            isinstance(rmin, bool)
            or isinstance(rmax, bool)
            or isinstance(drive, bool)
            or not isinstance(rmin, int)
            or not isinstance(rmax, int)
            or not isinstance(drive, int)
            or not (0 <= rmin < rmax <= 4095 and drive in (0, 1))
        ):
            raise ValueError(f"Invalid SO101 encoder calibration for {motor}")
    return calibration


def dm1_flash_resolve_joint_units(
    robot: str,
    state_space: str,
    joint_units: Any = None,
    calibration: Any = None,
) -> tuple[str, dict[str, Any] | None]:
    """Check units and calibration. The function accepts the units it returned."""
    if robot == "so101" and state_space == "joint":
        resolved = (
            "lerobot_degrees" if joint_units is None else str(joint_units).strip()
        )
        if resolved not in ("lerobot_degrees", "lerobot_normalized", "urdf_radians"):
            raise ValueError("Unsupported SO101 joint_units")
        cal = dm1_flash_validate_so101_calibration(calibration)
        if resolved == "lerobot_normalized" and cal is None:
            raise ValueError("Normalized SO101 state requires calibration")
        return resolved, cal
    if robot == "so101_nexarm" and state_space == "joint":
        if calibration is not None:
            raise ValueError("so101_nexarm uses fixed embedded SO101 calibration")
        per_arm = {"left": "lerobot_degrees", "right": "urdf_radians"}
        if joint_units not in (None, "mixed", per_arm):
            raise ValueError("Confirm SO101 left calibration hash and joint units")
        return "mixed", None
    if robot in ("so101", "so101_nexarm"):
        if joint_units not in (None, "radians") or calibration is not None:
            raise ValueError("Do not mix joint units with poses")
    elif calibration is not None:
        raise ValueError(f"Calibration is only supported for so101, got {robot!r}")
    elif joint_units not in (None, "rad", "radians"):
        raise ValueError("Joint angles in radians only")
    return "radians", None


def is_dm1_flash_package(model_path: str) -> bool:
    """Identify local DM1-Flash checkpoints from checkpoint metadata."""
    try:
        config = json.loads(
            (Path(model_path).expanduser() / "config.json").read_bytes()
        )
    except (OSError, ValueError):
        return False
    return (
        isinstance(config, dict) and config.get("model_type") in DM1_FLASH_MODEL_TYPES
    )


def validate_dm1_flash_checkpoint_dir(path: Path) -> dict[str, Any]:
    """Validate required DM1-Flash checkpoint files and top-level architecture."""
    missing = [name for name in DM1_FLASH_REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise ValueError(
            f"DM1-Flash checkpoint at {path} is missing required files: {missing}"
        )
    config = json.loads((path / "config.json").read_bytes())
    if (
        not isinstance(config, dict)
        or config.get("model_type") not in DM1_FLASH_MODEL_TYPES
    ):
        raise ValueError(
            f"Expected DM1-Flash model_type in {DM1_FLASH_MODEL_TYPES} in {path / 'config.json'}"
        )
    if config.get("action_dim") != 64 or config.get("chunk_size") != 50:
        raise ValueError(
            f"DM1-Flash requires action_dim=64 and chunk_size=50, got "
            f"action_dim={config.get('action_dim')!r}, chunk_size={config.get('chunk_size')!r}"
        )
    return config


def validate_dm1_flash_tp_size(cfg: dict[str, Any], tp_size: int) -> None:
    """Check that tp_size splits every sharded dimension. KV heads may replicate."""
    text = cfg["vlm_config"]["text_config"]
    dims = [
        (text, "linear_num_key_heads"),
        (text, "linear_num_value_heads"),
        (text, "vocab_size"),
    ]
    for part in (text, cfg["action_config"]):
        dims += [(part, "num_attention_heads"), (part, "intermediate_size")]
        kv_heads = part["num_key_value_heads"]
        if kv_heads % tp_size and tp_size % kv_heads:
            raise ValueError(
                f"DM1-Flash tp_size={tp_size} must divide or be a multiple of "
                f"num_key_value_heads={kv_heads}"
            )
    for part, name in dims:
        if part[name] % tp_size:
            raise ValueError(
                f"DM1-Flash tp_size={tp_size} must divide {name}={part[name]}"
            )


@dataclass
class DM1FlashPipelineConfig(PipelineConfig):
    """Pipeline configuration for Dexmal DM1-Flash TP and DP serving."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.VLA_ACTION,
    )
    should_use_guidance: bool = False
    enable_autocast: bool = False
    dit_precision: str = "bf16"
    supports_auto_residency: bool = False
    enable_action_cuda_graph: bool = True
    enable_cot: bool = True
    max_cot_tokens: int = 1024
    default_robot: str = "piperx"
    default_control: str = "tcp"
    max_sessions: int = 32
    # GPU bytes per rank for ViT features of repeated history clips, 0 disables reuse.
    # Only BF16 on Hopper reuses them, where a reused feature equals a recomputed one.
    vision_feature_cache_bytes: int = 256 << 20

    policy_family: str = "dm1_flash"
    image_keys: tuple[str, ...] = field(
        init=False, default=("head", "left_wrist", "right_wrist")
    )
    image_size: tuple[int, int] = field(init=False, default=(480, 640))
    state_dim: int = field(init=False, default=14)
    action_dim: ClassVar[int] = 64
    output_action_dim: int = field(init=False, default=14)
    action_horizon: ClassVar[int] = 50
    default_num_inference_steps: ClassVar[int] = 10

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        if self.dit_precision not in ("bf16", "fp32"):
            raise ValueError("DM1-Flash supports dit_precision in ('bf16', 'fp32')")
        if type(self.enable_action_cuda_graph) is not bool:
            raise ValueError("enable_action_cuda_graph must be a boolean")
        if type(self.enable_cot) is not bool:
            raise ValueError("enable_cot must be a boolean")
        if type(self.max_cot_tokens) is not int or not (
            1 <= self.max_cot_tokens <= 3072
        ):
            raise ValueError("max_cot_tokens must be an integer in [1, 3072]")
        if self.default_robot not in DM1_FLASH_ROBOTS:
            raise ValueError(
                f"default_robot must be one of {DM1_FLASH_ROBOTS}, got {self.default_robot!r}"
            )
        if self.default_control not in DM1_FLASH_CONTROLS:
            raise ValueError(
                f"default_control must be one of {DM1_FLASH_CONTROLS}, got {self.default_control!r}"
            )
        if type(self.max_sessions) is not int or self.max_sessions < 1:
            raise ValueError("max_sessions must be a positive integer")
        if (
            type(self.vision_feature_cache_bytes) is not int
            or self.vision_feature_cache_bytes < 0
        ):
            raise ValueError(
                "vision_feature_cache_bytes must be a non-negative integer"
            )
        default_state_space = "eef" if self.default_control == "eef" else "joint"
        self.image_keys = dm1_flash_robot_cameras(self.default_robot)
        self.state_dim = dm1_flash_robot_width(self.default_robot, default_state_space)
        self.output_action_dim = dm1_flash_robot_width(
            self.default_robot, self.default_control
        )

    def validate_server_args(self, server_args: Any) -> None:
        tp_size = server_args.tp_size
        if (
            server_args.num_gpus != server_args.dp_size * tp_size
            or server_args.sp_degree != 1
            or server_args.pp_size != 1
            or server_args.disagg_role != "monolithic"
            or server_args.disagg_mode
            or server_args.enable_cfg_parallel
        ):
            raise ValueError(
                "DM1-Flash supports monolithic tensor parallelism (--tp-size) and "
                "data parallelism (--dp-size) with num_gpus == dp_size * tp_size "
                "(SP, PP, and CFG parallelism disabled)"
            )
        if self.enable_autocast or server_args.quantization is not None:
            raise ValueError(
                "DM1-Flash supports BF16 or FP32 weights with autocast and quantization disabled"
            )
        if (
            server_args.dit_cpu_offload
            or server_args.dit_layerwise_offload
            or server_args.image_encoder_cpu_offload
            or server_args.text_encoder_cpu_offload
            or server_args.enable_torch_compile
            or server_args.webui
        ):
            raise ValueError(
                "DM1-Flash requires resident GPU weights with offload, torch.compile, and webui disabled"
            )
        if (
            server_args.lora_path is not None
            or server_args.attention_backend is not None
            or server_args.cache_dit_config is not None
        ):
            raise ValueError(
                "DM1-Flash does not support --lora-path, --attention-backend, or --cache-dit-config"
            )
        model_path = Path(server_args.model_path).expanduser()
        if model_path.is_dir():
            cfg = validate_dm1_flash_checkpoint_dir(model_path)
            validate_dm1_flash_tp_size(cfg, tp_size)

    def estimate_request_cost(self, batch: Any) -> float:
        steps = batch.num_inference_steps or self.default_num_inference_steps
        return float(self.action_horizon * self.action_dim * steps)

    def custom_action_router(self) -> Any:
        from sglang.multimodal_gen.runtime.entrypoints.action.dm1_flash import router

        return router

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        default_state_space = "eef" if self.default_control == "eef" else "joint"
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": self.policy_family,
            "input": {
                "image_keys": list(self.image_keys),
                "image_size": list(self.image_size),
                "state_dim": self.state_dim,
                "default_robot": self.default_robot,
                "default_control": self.default_control,
                "supported_robots": list(DM1_FLASH_ROBOTS),
                "supported_modes": list(DM1_FLASH_MODES)
                if self.enable_cot
                else ["no_cot"],
                "supported_controls": list(DM1_FLASH_CONTROLS),
            },
            "output": {
                "action_type": "continuous",
                "action_horizon": self.action_horizon,
                "action_dim": self.output_action_dim,
                "padded_action_dim": self.action_dim,
                "dtype": "float32",
            },
            "runtime": {
                "materialize_dtype": self.dit_precision,
                "enable_autocast": self.enable_autocast,
                "enable_cot": self.enable_cot,
                "max_cot_tokens": self.max_cot_tokens,
            },
            "defaults": {
                "num_inference_steps": self.default_num_inference_steps,
                "mode": "no_cot",
                "robot": self.default_robot,
                "control": self.default_control,
                "state_space": default_state_space,
                "joint_units": dm1_flash_resolve_joint_units(
                    self.default_robot, default_state_space
                )[0],
            },
            "capabilities": {
                "realtime_websocket": True,
                "openpi_websocket": False,
                "dexinf_http_api": True,
                "cot_reasoning": self.enable_cot,
                "history_frames": 16,
                "cuda_graph": self.enable_action_cuda_graph,
                "batch_inputs": False,
                "multiple_candidates": False,
            },
        }


def register() -> None:
    from sglang.multimodal_gen.configs.sample.dm1_flash import DM1FlashSamplingParams
    from sglang.multimodal_gen.registry import (
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS,
        register_configs,
    )

    register_configs(
        sampling_param_cls=DM1FlashSamplingParams,
        pipeline_config_cls=DM1FlashPipelineConfig,
        hf_model_paths=DM1_FLASH_HF_PATHS,
    )
    for path in DM1_FLASH_HF_PATHS:
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS[path.lower()] = "DM1FlashPipeline"
