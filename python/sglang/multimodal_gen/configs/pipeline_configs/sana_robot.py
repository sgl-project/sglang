# SPDX-License-Identifier: Apache-2.0
"""SANA-Robot-AR pipeline configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sglang.multimodal_gen.configs.models.dits.sana_robot import SanaRobotConfig
from sglang.multimodal_gen.configs.models.encoders.base import EncoderConfig
from sglang.multimodal_gen.configs.models.encoders.gemma2 import Gemma2Config
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.sana_video2 import (
    SanaVideo2VAEConfig,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType

# The weight file of every released checkpoint.
RELEASE_WEIGHTS = {
    "Efficient-Large-Model/SANA-Robot-AR-LIBERO": "sana_robot_ar_libero.pth"
}
SANA_ROBOT_HF_PATHS = list(RELEASE_WEIGHTS)
RELEASE_FORMAT = "sana_robot_zip_v1"
DEFAULT_VAE_ID = "Efficient-Large-Model/LTX-2.3-Diffusers"
DEFAULT_TEXT_ENCODER_ID = "Efficient-Large-Model/gemma-2-2b-it"


@dataclass(frozen=True)
class SanaRobotRecipe:
    """How a released checkpoint was evaluated: the pixel size of its cameras, the control steps of a chunk,
    between two video frames and between two generated chunks, the sampler and the token layout."""

    view_sizes: tuple[tuple[int, int], ...]
    chunk_size: int = 32
    video_frame_stride: int = 4
    n_action_steps: int = 16
    num_inference_steps: int = 2
    video_flow_shift: float = 5.0
    action_flow_shift: float = 1.0
    video_cfg_scale: float = 1.0
    spatial_layout: str = "2x2"
    sliding_window_chunks: int = 1


# Keyed by the file name of the released weights.
RECIPES: dict[str, SanaRobotRecipe] = {
    "sana_robot_ar_libero.pth": SanaRobotRecipe(view_sizes=((256, 256), (256, 256))),
}


def release_weights(model_path: str | Path) -> Path | None:
    """The weight file of a local release directory (``meta.json``, ``normalization.json``, one ``.pth``)."""
    root = Path(model_path).expanduser()
    weights = sorted(root.glob("*.pth")) if root.is_dir() else []
    return weights[0] if len(weights) == 1 else None


def is_sana_robot_release(model_path: str) -> bool:
    """Whether a local directory holds a released SANA-Robot-AR checkpoint."""
    root = Path(model_path).expanduser()
    try:
        meta = json.loads((root / "meta.json").read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(meta, dict)
        and meta.get("format") == RELEASE_FORMAT
        and release_weights(root) is not None
        and (root / "normalization.json").is_file()
    )


def resolve_sana_robot_release(
    model_path: str, *, revision: str | None = None, weights: bool = True
) -> Path:
    """Local directory of a release, downloading it from the Hub if needed."""
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        maybe_download_model,
    )

    patterns = ["meta.json", "normalization.json"] + (["*.pth"] if weights else [])
    # A Hub release holds one weight file next to its metadata.
    return Path(
        maybe_download_model(
            str(Path(model_path).expanduser()),
            allow_patterns=patterns,
            revision=revision,
        )
    )


@dataclass
class SanaRobotPipelineConfig(PipelineConfig):
    """SANA-Robot-AR: a world action model that generates the next action chunk of a robot from its cameras,
    its state and an instruction, on a memory of the episode."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False
    dit_config: SanaRobotConfig = field(default_factory=SanaRobotConfig)
    dit_precision: str = "bf16"
    vae_config: SanaVideo2VAEConfig = field(default_factory=SanaVideo2VAEConfig)
    vae_precision: str = "bf16"
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (Gemma2Config(),)
    )
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))

    # Read from the release (meta.json) and its recipe when the server starts.
    image_keys: tuple[str, ...] = ("image", "wrist_image")
    view_descriptions: tuple[str, ...] = ()
    view_slots: tuple[int, ...] = (0, 2)
    embodiment: str = ""
    action_mode: str = "robot_base_eef"
    resize: str = "crop"
    fps: float = 20.0
    state_slots: tuple[int, ...] = ()
    action_slots: tuple[int, ...] = ()
    recipe: SanaRobotRecipe = field(
        default_factory=lambda: RECIPES["sana_robot_ar_libero.pth"]
    )
    action_dim: int = 10
    output_action_dim: int = 10
    action_horizon: int = 16
    default_num_inference_steps: int = 2
    guidance_scale: float = 1.0
    inference_seed: int = 0

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = False

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        if server_args.num_gpus != 1:
            raise NotImplementedError("SANA-Robot-AR runs on one GPU")
        if server_args.tp_size != 1 or server_args.sp_degree != 1:
            raise NotImplementedError(
                "SANA-Robot-AR supports no tensor or sequence parallelism"
            )
        release = resolve_sana_robot_release(
            server_args.model_path, revision=server_args.revision, weights=False
        )
        self.adopt_release(release, server_args.model_path)

    def adopt_release(self, release: Path, model_path: str) -> None:
        """Take the cameras, the robot slots and the prompt fields of a release, and its recipe."""
        meta_file = Path(release) / "meta.json"
        if not meta_file.is_file():
            raise ValueError(
                f"{model_path} is not a released SANA-Robot-AR checkpoint (meta.json, normalization.json and the "
                "weights); the -LeRobot repositories are LeRobot policy checkpoints"
            )
        meta = json.loads(meta_file.read_text())
        local = release_weights(model_path)
        weight_name = (
            local.name if local is not None else RELEASE_WEIGHTS.get(str(model_path))
        )
        if weight_name not in RECIPES:
            raise NotImplementedError(
                f"No SANA-Robot-AR recipe for {model_path}; supported releases: {SANA_ROBOT_HF_PATHS}"
            )
        recipe = RECIPES[weight_name]
        views = meta["views"]
        if len(views) != len(recipe.view_sizes):
            raise ValueError("The release's cameras do not match its recipe")
        self.recipe = recipe
        self.image_keys = tuple(view["name"] for view in views)
        self.view_descriptions = tuple(view["description"] for view in views)
        self.view_slots = tuple(int(view["slot"]) for view in views)
        self.embodiment = meta["embodiment"]
        self.action_mode = meta["action_mode"]
        self.resize = meta.get("resize", "crop")
        self.fps = float(meta["fps"])
        self.state_slots = tuple(int(slot) for slot in meta["state_slots"])
        self.action_slots = tuple(int(slot) for slot in meta["action_slots"])
        self.action_dim = self.output_action_dim = len(self.action_slots)
        self.action_horizon = recipe.n_action_steps
        self.default_num_inference_steps = recipe.num_inference_steps
        self.guidance_scale = recipe.video_cfg_scale
        arch = self.dit_config.arch_config
        arch.actions_per_chunk = recipe.chunk_size
        arch.sliding_window_chunks = recipe.sliding_window_chunks
        arch.spatial_layout = recipe.spatial_layout

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        recipe = self.recipe
        frames = recipe.n_action_steps // recipe.video_frame_stride
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": "sana_robot",
            "input": {
                "image_keys": list(self.image_keys),
                "image_size": [list(size) for size in recipe.view_sizes],
                "frames": (
                    f"1 per camera on the first call of a session, then {frames}: the frames of every "
                    f"{recipe.video_frame_stride}th control step since the last call, oldest first"
                ),
                "state_dim": len(self.state_slots),
                "state_slots": list(self.state_slots),
                "session_id": "calls with the same id continue one episode",
            },
            "output": {
                "action_type": "continuous",
                "action_horizon": self.action_horizon,
                "action_dim": self.output_action_dim,
                "action_slots": list(self.action_slots),
                "dtype": "float32",
            },
            "defaults": {
                "num_inference_steps": self.default_num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "control_frequency": self.fps,
                "chunk_size": recipe.chunk_size,
                "video_frame_stride": recipe.video_frame_stride,
            },
            "capabilities": {
                "exact_prefix_cache": False,
                "realtime_websocket": False,
                "openpi_websocket": False,
                "batch_inputs": False,
                "multiple_candidates": False,
            },
        }

    def estimate_request_cost(self, batch) -> float:
        steps = batch.num_inference_steps or self.default_num_inference_steps
        return float(steps)


def register():
    from sglang.multimodal_gen.configs.sample.sana_robot import SanaRobotSamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=SanaRobotSamplingParams,
        pipeline_config_cls=SanaRobotPipelineConfig,
        hf_model_paths=SANA_ROBOT_HF_PATHS,
        model_detectors=[lambda hf_id: "sana-robot-ar" in hf_id.lower()],
    )
