# SPDX-License-Identifier: Apache-2.0
"""Serving contract for the original Robbyant LingBot-VLA-2.0 releases."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType

ROBOTWIN_REPO = "robbyant/lingbot-vla-v2-6b-robotwin"
ROBOTWIN_SUBDIR = "checkpoints/global_step_50000/hf_ckpt"
LINGBOT_VLA2_HF_PATHS = ["robbyant/lingbot-vla-v2-6b", ROBOTWIN_REPO]
QWEN3_VL_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
QWEN3_VL_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
BASE_CAMERAS = ("camera_top", "camera_wrist_left", "camera_wrist_right")
ROBOTWIN_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
# Both releases have a minimal config.json shared by other Qwen3-VL policies.
# Confirm the action, sparse expert, and visual branches in the original index.
_POLICY_WEIGHTS = {
    "model.action_in_proj.weight",
    "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.shared_expert.up_proj.weight",
    "model.qwenvl_with_expert.qwenvl.model.visual.patch_embed.proj.weight",
}


def local_checkpoint_layout(path: Path) -> tuple[Path, Path | None]:
    """Resolve a release root or its original nested RoboTwin hf_ckpt."""
    path = Path(path).expanduser().absolute()
    # Keep the recipe beside the release even when hf_ckpt is a symlink,
    # and also recognize aliases pointing into the original release layout.
    for weights in (path, path.resolve()):
        if weights.name == "hf_ckpt" and weights.parent.parent.name == "checkpoints":
            recipe = weights.parents[2] / "lingbotvla_cli.yaml"
            if not recipe.is_file():
                raise FileNotFoundError(f"RoboTwin raw weights require {recipe}")
            return weights, recipe
    recipe = path / "lingbotvla_cli.yaml"
    if recipe.is_file() or (path / ROBOTWIN_SUBDIR).is_dir():
        if not recipe.is_file():
            raise FileNotFoundError(f"RoboTwin raw weights require {recipe}")
        return path / ROBOTWIN_SUBDIR, recipe
    return path, None


def is_lingbot_vla2_package(model_path: str) -> bool:
    """Identify renamed local releases by their original checkpoint metadata."""
    try:
        path = Path(model_path).expanduser()
        if not path.is_dir():
            return False
        weights, _ = local_checkpoint_layout(path)
        config = json.loads((weights / "config.json").read_bytes())
        if not isinstance(config, dict) or config.get("vlm_family") != "qwen3_vl":
            return False
        index = json.loads((weights / "model.safetensors.index.json").read_bytes())
        return (
            isinstance(index, dict)
            and isinstance(index.get("weight_map"), dict)
            and _POLICY_WEIGHTS.issubset(index["weight_map"])
        )
    except (OSError, ValueError):
        return False


def _recipe_features(data: dict, key: str) -> list[tuple]:
    import yaml

    features = []
    # The published CLI recipe serializes each single-feature mapping as a
    # string. The source training YAML contains ordinary mappings.
    for entry in data.get(key, []):
        feature = yaml.safe_load(entry) if isinstance(entry, str) else entry
        if not isinstance(feature, dict) or len(feature) != 1:
            raise ValueError(f"Invalid RoboTwin {key} entry {entry!r}")
        features.extend(feature.items())
    return features


@dataclass
class LingBotVLA2PipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    supported_task_types: ClassVar = (ModelTaskType.VLA_ACTION,)
    should_use_guidance: bool = False
    enable_autocast: bool = False
    dit_precision: str = "bf16"
    supports_auto_residency: bool = False
    enable_action_cuda_graph: bool = True
    prefix_cuda_graph_max_entries: int = 2
    action_cuda_graph_max_entries: int = 8
    inputs_normalized: bool | None = None
    image_keys: tuple[str, ...] = field(init=False, default=())
    image_size: tuple[int, int] = field(init=False, default=(0, 0))
    state_dim: int = field(init=False, default=0)
    action_dim: int = field(init=False, default=0)
    output_action_dim: int = field(init=False, default=0)
    action_horizon: int = field(init=False, default=0)
    default_num_inference_steps: int = field(init=False, default=0)

    def validate_server_args(self, server_args: Any) -> None:
        if (
            type(self.action_cuda_graph_max_entries) is not int
            or self.action_cuda_graph_max_entries < 0
        ):
            raise ValueError(
                "action_cuda_graph_max_entries must be a non-negative integer"
            )
        if (
            type(self.prefix_cuda_graph_max_entries) is not int
            or self.prefix_cuda_graph_max_entries < 0
        ):
            raise ValueError(
                "prefix_cuda_graph_max_entries must be a non-negative integer"
            )
        if (
            server_args.num_gpus != 1
            or getattr(server_args, "disagg_role", "monolithic") != "monolithic"
            or getattr(server_args, "enable_cfg_parallel", False)
            or any(
                getattr(server_args, name, 1) not in (None, 1)
                for name in ("tp_size", "sp_degree", "pp_size", "dp_size")
            )
        ):
            raise ValueError("LingBot-VLA-2.0 requires monolithic inference on one GPU")
        if (
            self.dit_precision not in ("bf16", "fp32")
            or self.enable_autocast
            or getattr(server_args, "quantization", None)
        ):
            raise ValueError(
                "LingBot-VLA-2.0 supports BF16 or FP32 weights with autocast disabled"
            )
        if any(
            getattr(server_args, name, False)
            for name in (
                "dit_cpu_offload",
                "dit_layerwise_offload",
                "image_encoder_cpu_offload",
                "text_encoder_cpu_offload",
                "enable_torch_compile",
            )
        ):
            raise ValueError(
                "LingBot-VLA-2.0 requires resident GPU weights and torch.compile disabled"
            )
        model_path = server_args.model_path
        if Path(model_path).expanduser().is_dir():
            _, recipe = local_checkpoint_layout(Path(model_path))
            if not is_lingbot_vla2_package(model_path):
                raise ValueError(
                    f"Expected original Robbyant sharded weights at {model_path}"
                )
        else:
            if model_path not in LINGBOT_VLA2_HF_PATHS:
                raise ValueError(
                    f"Unknown Robbyant LingBot-VLA-2.0 release {model_path!r}"
                )
            recipe = None
            if model_path == ROBOTWIN_REPO:
                from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
                    hf_hub_download,
                )

                recipe = Path(
                    hf_hub_download(
                        model_path, "lingbotvla_cli.yaml", revision=server_args.revision
                    )
                )

        canonical = recipe is None
        if (
            self.inputs_normalized is not None
            and self.inputs_normalized is not canonical
        ):
            raise ValueError(
                f"This LingBot-VLA-2.0 checkpoint requires inputs_normalized={str(canonical).lower()}"
            )
        self.inputs_normalized = canonical
        # The Base config contains only the VLM family. These are the canonical
        # dimensions and camera order from the published real_robot recipe.
        self.action_dim = 55
        self.action_horizon = 50
        self.default_num_inference_steps = 10
        self.state_dim = self.output_action_dim = 55 if canonical else 14
        self.image_keys = BASE_CAMERAS if canonical else ROBOTWIN_CAMERAS
        self.image_size = (256, 256)
        if recipe is not None:
            import yaml

            training = yaml.safe_load(recipe.read_bytes())
            if (
                not isinstance(training, dict)
                or training.get("model", {}).get("config_key") != "LingbotVLAV2Config"
            ):
                raise ValueError(f"Expected LingbotVLAV2Config in {recipe}")
            data, train = training["data"], training["train"]
            joints = _recipe_features(data, "joints")
            norms = dict(_recipe_features(data, "norm_type"))
            if (
                data.get("data_name") not in (None, "multi", "robotwin")
                or data.get("norm_stats_file")
                or (
                    "joints" in data
                    and joints[:3]
                    != [
                        ("arm.position", 14),
                        ("end.position", 14),
                        ("effector.position", 2),
                    ]
                )
                or (
                    "norm_type" in data
                    and any(
                        norms.get(key) != "bounds_99_woclip"
                        for key in ("arm.position", "effector.position")
                    )
                )
            ):
                raise ValueError(f"Unsupported RoboTwin robot calibration in {recipe}")
            if (
                tuple(data["cameras"]) != BASE_CAMERAS
                or train["max_state_dim"] != 55
                or train["max_action_dim"] != 55
                or train["chunk_size"] != 50
            ):
                raise ValueError(
                    f"Unsupported RoboTwin observation or action layout in {recipe}"
                )
            size = data["img_size"]
            if type(size) is not int or size <= 0:
                raise ValueError(f"Invalid RoboTwin img_size in {recipe}")
            self.image_size = (size, size)

    def supports_openpi_endpoint(self) -> bool:
        return True

    def supports_dynamic_batching(self):
        return True

    def supports_native_grouped_requests(self):
        return True

    def estimate_request_cost(self, batch) -> float:
        return float(self.action_horizon * self.action_dim * batch.num_inference_steps)

    def custom_action_router(self):
        if self.inputs_normalized or self.output_action_dim != 14:
            return None
        from sglang.multimodal_gen.runtime.entrypoints.action.lingbot_vla_v2 import (
            router,
        )

        return router

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        prefix_graph = (
            self.dit_precision == "bf16" and self.prefix_cuda_graph_max_entries > 0
        )
        cuda_graph = self.enable_action_cuda_graph and (
            prefix_graph or self.action_cuda_graph_max_entries > 0
        )
        if cuda_graph and self.inputs_normalized and not prefix_graph:
            from sglang.kernels import PlatformInfo, select_kernel

            cuda_graph = select_kernel(
                "diffusion.lingbot_vla_routed_experts"
            ).is_available(PlatformInfo.detect())
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": "lingbot_vla_v2",
            "input": {
                "state_dim": self.state_dim,
                "state_normalized": self.inputs_normalized,
                "image_keys": list(self.image_keys),
                "required_image_count": 1
                if self.inputs_normalized
                else len(self.image_keys),
                "image_size": list(self.image_size),
            },
            "output": {
                "action_type": "continuous",
                "action_dim": self.output_action_dim,
                "padded_action_dim": self.action_dim,
                "action_horizon": self.action_horizon,
                "normalized": self.inputs_normalized,
                "dtype": "float32",
            },
            "runtime": {
                "materialize_dtype": self.dit_precision,
                "enable_autocast": self.enable_autocast,
            },
            "defaults": {"num_inference_steps": self.default_num_inference_steps},
            "capabilities": {
                "realtime_websocket": True,
                "openpi_websocket": True,
                "cuda_graph": cuda_graph,
                "batch_inputs": False,
                "multiple_candidates": False,
            },
        }


def register():
    from sglang.multimodal_gen.configs.sample import LingBotVLA2SamplingParams
    from sglang.multimodal_gen.registry import (
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS,
        register_configs,
    )

    register_configs(
        sampling_param_cls=LingBotVLA2SamplingParams,
        pipeline_config_cls=LingBotVLA2PipelineConfig,
        hf_model_paths=LINGBOT_VLA2_HF_PATHS,
        model_detectors=[lambda name: name.lower() == "lingbotvla2pipeline"],
    )
    for path in LINGBOT_VLA2_HF_PATHS:
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS[path.lower()] = (
            "LingBotVLA2Pipeline"
        )
