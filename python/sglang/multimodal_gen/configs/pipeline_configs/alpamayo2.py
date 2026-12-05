# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Alpamayo 2 Super: driving reasoning + future ego trajectory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType

ALPAMAYO2_HF_PATHS = ["nvidia/Alpamayo2-Super"]

# Cameras of the training data, in prompt order.
ALPAMAYO2_CAMERAS = (
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_right_70fov",
    "camera_front_tele_30fov",
)


@dataclass
class Alpamayo2PipelineConfig(PipelineConfig):
    """Defaults follow ``sample_trajectories_from_data`` of the release."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.VLA_ACTION,
    )
    should_use_guidance: bool = False
    materialize_dtype: str = "bf16"

    policy_family: str = "alpamayo2"
    image_keys: tuple[str, ...] = ALPAMAYO2_CAMERAS
    # Frames per camera, oldest first, as in the PhysicalAI-AV samples.
    num_frames: int = 4
    history_waypoints: int = 16
    # The output is the future ego path: 64 waypoints at 10 Hz, xyz in meters.
    action_horizon: int = 64
    action_dim: int = 3
    output_action_dim: int = 3
    state_dim: int = 0

    default_num_inference_steps: int = 10
    temperature: float = 0.6
    top_p: float = 0.98
    top_k: int | None = None
    max_generation_length: int = 256
    max_trajectory_samples: int = 16
    inference_seed: int = 0
    # Replay the decode step and the denoising loop from CUDA graphs
    # (single GPU, FA3-capable devices; captured on the first request of
    # each trajectory-sample count).
    enable_cuda_graph: bool = True

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        if server_args.sp_degree not in (None, 1):
            raise ValueError("Alpamayo 2 does not support sequence parallelism")
        if server_args.tp_size not in (None, 1, 2, 4, 8):
            raise ValueError("Alpamayo 2 supports tp_size 1, 2, 4 or 8")

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": self.policy_family,
            "input": {
                "image_keys": list(self.image_keys),
                "frames_per_camera": self.num_frames,
                "ego_history_xyz": [self.history_waypoints, 3],
                "ego_history_rot": [self.history_waypoints, 3, 3],
            },
            "output": {
                "action_type": "trajectory",
                "action_horizon": self.action_horizon,
                "action_dim": self.output_action_dim,
                "dt_seconds": 0.1,
                "dtype": "float32",
                "extras": ["rotation", "chain_of_causation", "meta_action"],
            },
            "defaults": {
                "num_inference_steps": self.default_num_inference_steps,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "max_generation_length": self.max_generation_length,
                "num_traj_samples": 1,
            },
            "capabilities": {
                "realtime_websocket": False,
                "openpi_websocket": False,
                "batch_inputs": False,
                "multiple_candidates": True,
            },
        }


def register():
    from sglang.multimodal_gen.configs.sample.alpamayo2 import Alpamayo2SamplingParams
    from sglang.multimodal_gen.registry import (
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS,
        register_configs,
    )

    register_configs(
        sampling_param_cls=Alpamayo2SamplingParams,
        pipeline_config_cls=Alpamayo2PipelineConfig,
        hf_model_paths=ALPAMAYO2_HF_PATHS,
        model_detectors=[lambda name: "alpamayo2" in name.lower().replace("-", "")],
    )
    for path in ALPAMAYO2_HF_PATHS:
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS[path.lower()] = "Alpamayo2Pipeline"
