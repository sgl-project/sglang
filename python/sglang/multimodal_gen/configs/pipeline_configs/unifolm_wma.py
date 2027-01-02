# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.unifolm_wma import (
    ACTION_MODES,
    MAX_FPS,
    MAX_INFERENCE_STEPS,
    POLICY_MODE,
    SIMULATION_MODE,
    UnifoLMWMASamplingParams,
    check_count,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Width states and actions are padded to in the model.
_VECTOR_DIM = 16
_POLICY_ACTION_TOKENS = ("zero", "omit")


class UnifoLMWMAArch(msgspec.Struct, frozen=True):
    """Network sizes of the WMA-0 Dual checkpoint."""

    model_channels: int = 320
    channel_mult: tuple[int, ...] = (1, 2, 4, 4)
    attention_levels: tuple[int, ...] = (0, 1, 2)
    num_res_blocks: int = 2
    head_dim: int = 64
    init_attn_heads: int = 8
    context_dim: int = 1024
    num_frames: int = 16
    obs_steps: int = 2
    vector_dim: int = _VECTOR_DIM
    latent_channels: int = 4
    latent_size: tuple[int, int] = (40, 64)
    tokens_per_frame: int = 16
    text_len: int = 77
    head_down_dims: tuple[int, ...] = (256, 512, 1024, 2048)
    clip_vision_dim: int = 1280
    resampler_depth: int = 4
    resampler_heads: int = 12
    action_projector_heads: int = 16
    vae_channels: tuple[int, ...] = (128, 256, 512, 512)


class UnifoLMWMARobot(msgspec.Struct, frozen=True):
    """Min/max statistics of one robot, in the robot's own units."""

    tag: str
    state_min: tuple[float, ...]
    state_max: tuple[float, ...]
    action_min: tuple[float, ...]
    action_max: tuple[float, ...]

    @property
    def state_dim(self) -> int:
        return len(self.state_min)

    @property
    def action_dim(self) -> int:
        return len(self.action_min)


# Stands in when no statistics folder is given: values stay in the model's [-1, 1] units.
NORMALIZED_ROBOT = UnifoLMWMARobot(
    tag="normalized",
    state_min=(-1.0,) * _VECTOR_DIM,
    state_max=(1.0,) * _VECTOR_DIM,
    action_min=(-1.0,) * _VECTOR_DIM,
    action_max=(1.0,) * _VECTOR_DIM,
)


def _read_bounds(
    stats: dict[str, torch.Tensor], *, name: str, path: Path
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    bounds = []
    for key in (f"{name}/min", f"{name}/max"):
        if key not in stats:
            raise ValueError(f"{path} has no {key!r}")
        value = stats[key]
        if value.ndim != 1 or not 1 <= len(value) <= _VECTOR_DIM:
            raise ValueError(
                f"{key!r} in {path} must be a vector of 1 to {_VECTOR_DIM} values, "
                f"got shape {tuple(value.shape)}"
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"{key!r} in {path} must be finite")
        bounds.append(tuple(value.double().tolist()))
    low, high = bounds
    if len(low) != len(high):
        raise ValueError(
            f"'{name}/min' and '{name}/max' in {path} differ in length: "
            f"{len(low)} and {len(high)}"
        )
    if any(lower > upper for lower, upper in zip(low, high)):
        raise ValueError(f"'{name}/min' exceeds '{name}/max' in {path}")
    return low, high


def _load_robot(folder: Path) -> UnifoLMWMARobot:
    path = folder / "meta_data" / "stats.safetensors"
    try:
        stats = load_file(path)
    except (OSError, SafetensorError) as error:
        raise ValueError(f"Cannot read robot statistics {path}: {error}") from None
    state_min, state_max = _read_bounds(stats, name="observation.state", path=path)
    action_min, action_max = _read_bounds(stats, name="action", path=path)
    return UnifoLMWMARobot(
        tag=folder.name,
        state_min=state_min,
        state_max=state_max,
        action_min=action_min,
        action_max=action_max,
    )


def load_robots(stats_dir: Path) -> dict[str, UnifoLMWMARobot]:
    """One robot per ``<tag>/meta_data/stats.safetensors`` under ``stats_dir``."""
    if not stats_dir.is_dir():
        raise ValueError(f"action_stats_dir {stats_dir} is not a folder")
    folders = sorted(
        path
        for path in stats_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not folders:
        raise ValueError(f"action_stats_dir {stats_dir} has no robot statistics folder")
    return {folder.name: _load_robot(folder) for folder in folders}


@dataclass
class UnifoLMWMAPipelineConfig(PipelineConfig):
    """Configuration for Unitree UnifoLM-WMA-0 Dual in policy and simulation mode."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False
    generator_device: str | None = None
    policy_family: str = "unifolm_wma"
    # Of the UNet and the two heads, "fp32" or "bf16"; the encoders, the VAE and the
    # sampler run in fp32 with either.
    dit_precision: str = "fp32"

    # <tag>/meta_data/stats.safetensors per robot; None serves NORMALIZED_ROBOT only.
    action_stats_dir: str | None = None
    # Robot of requests that name none.
    default_embodiment_tag: str | None = None
    # Steps of requests that give none, in policy and in simulation mode.
    default_num_inference_steps: int = 16
    default_simulation_steps: int = 50
    # Frame rate of the predicted chunk, a model input.
    default_fps: int = 15
    # Action tokens of policy requests: "zero" for the Dual checkpoint, "omit" (none at
    # all) for one fine-tuned for policy only, which cannot serve simulation mode.
    policy_action_tokens: str = "zero"
    action_horizon: int = 16
    action_dim: int = _VECTOR_DIM
    # (height, width)
    image_size: tuple[int, int] = (320, 512)

    arch: UnifoLMWMAArch = field(default_factory=UnifoLMWMAArch)
    # Filled by validate_server_args.
    robots: dict[str, UnifoLMWMARobot] = field(default_factory=dict)

    @property
    def output_action_dim(self) -> int:
        # Upper bound for the shared action postprocess stage.
        return self.action_dim

    @property
    def action_modes(self) -> tuple[str, ...]:
        """Values of action_mode this server accepts."""
        if self.policy_action_tokens == "omit":
            return (POLICY_MODE,)
        return ACTION_MODES

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        if "wma-0-base" in server_args.model_path.lower().replace("_", "-"):
            raise ValueError(
                f"{server_args.model_path} is not supported; only the "
                "UnifoLM-WMA-0-Dual checkpoint is"
            )
        if server_args.tp_size != 1 or server_args.sp_degree != 1:
            raise NotImplementedError(
                "UnifoLM-WMA-0 has no tensor or sequence parallelism (got "
                f"tp_size={server_args.tp_size}, sp_degree={server_args.sp_degree}); "
                "serve one replica per GPU with --num-gpus N --dp-size N"
            )
        if self.dit_precision not in ("fp32", "bf16"):
            raise ValueError(
                f"UnifoLM-WMA-0 runs in fp32 or bf16, got {self.dit_precision!r}"
            )
        if self.policy_action_tokens not in _POLICY_ACTION_TOKENS:
            raise ValueError(
                f"policy_action_tokens must be one of {_POLICY_ACTION_TOKENS}, "
                f"got {self.policy_action_tokens!r}"
            )
        for name, steps in (
            ("default_num_inference_steps", self.default_num_inference_steps),
            ("default_simulation_steps", self.default_simulation_steps),
        ):
            check_count(steps, name=name, maximum=MAX_INFERENCE_STEPS)
        check_count(self.default_fps, name="default_fps", maximum=MAX_FPS)
        # The HTTP process reads the statistics too, to validate requests.
        self._load_statistics()

    def _load_statistics(self) -> None:
        default = self.default_embodiment_tag
        if self.action_stats_dir is None:
            if default is not None:
                raise ValueError(
                    f"default_embodiment_tag {default!r} needs action_stats_dir; "
                    "without it each request must name embodiment_tag 'normalized' itself"
                )
            self.robots = {NORMALIZED_ROBOT.tag: NORMALIZED_ROBOT}
            logger.warning(
                "No action_stats_dir: only embodiment_tag 'normalized' is served, "
                "with states and actions in the model's [-1, 1] units"
            )
            return
        self.robots = load_robots(Path(self.action_stats_dir))
        if NORMALIZED_ROBOT.tag in self.robots:
            raise ValueError(
                f"rename the folder {NORMALIZED_ROBOT.tag!r} in {self.action_stats_dir}: "
                "as an embodiment_tag this name means the model's [-1, 1] units"
            )
        if default is not None and default not in self.robots:
            raise ValueError(
                f"default_embodiment_tag {default!r} is not one of the robots "
                f"{sorted(self.robots)}"
            )

    def resolve_robot(self, tag: str | None) -> UnifoLMWMARobot:
        """Robot a request addresses, falling back to the server default."""
        if tag is not None and not isinstance(tag, str):
            raise ValueError(f"embodiment_tag must be a string, got {tag!r}")
        if self.action_stats_dir is None:
            # Never chosen implicitly, not even as a server default: a client
            # expecting robot units must not get normalized actions.
            if tag != NORMALIZED_ROBOT.tag:
                raise ValueError(
                    "This server has no action_stats_dir: a request must name "
                    "embodiment_tag 'normalized' and use the model's [-1, 1] units "
                    f"(got {tag!r})"
                )
            return self.robots[tag]
        if tag is None:
            tag = self.default_embodiment_tag
        if tag is None:
            if len(self.robots) != 1:
                raise ValueError(
                    f"embodiment_tag is required; this server has {sorted(self.robots)}"
                )
            return next(iter(self.robots.values()))
        if tag not in self.robots:
            raise ValueError(
                f"Unknown embodiment_tag {tag!r}; this server has {sorted(self.robots)}"
            )
        return self.robots[tag]

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        observation_layout = {
            "video": "observation.video.top: 2 frames [H, W, 3] uint8, oldest first",
            "state": "observation.state: [2, state_dim] floats, oldest first",
            "language": f"input.task, in action_mode {POLICY_MODE!r} only",
        }
        defaults = {
            "action_mode": POLICY_MODE,
            "fps": self.default_fps,
            "num_inference_steps": self.default_num_inference_steps,
            "return_video": False,
        }
        if SIMULATION_MODE in self.action_modes:
            observation_layout["action"] = (
                f"observation.action: [{self.arch.num_frames}, action_dim] floats, "
                f"in action_mode {SIMULATION_MODE!r} only"
            )
            # What differs from the values above in this mode.
            defaults[SIMULATION_MODE] = {
                "num_inference_steps": self.default_simulation_steps,
                "return_video": True,
            }
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": self.policy_family,
            "input": {
                "image_size": list(self.image_size),
                "default_embodiment_tag": self.default_embodiment_tag,
                "observation_layout": observation_layout,
                "frame_spacing": "1/30 s, as in training: consecutive frames of a "
                "30 Hz camera",
            },
            "output": {
                "action_type": "continuous",
                "action_horizon": self.action_horizon,
                "padded_action_dim": self.action_dim,
                "dtype": "float32",
            },
            "robots": {
                tag: {"state_dim": robot.state_dim, "action_dim": robot.action_dim}
                for tag, robot in self.robots.items()
            },
            "runtime": {
                "materialize_dtype": self.dit_precision,
                "policy_action_tokens": self.policy_action_tokens,
            },
            "defaults": defaults,
            "capabilities": {
                "action_modes": list(self.action_modes),
                "realtime_websocket": True,
                "openpi_websocket": False,
                "batch_inputs": False,
                "multiple_candidates": False,
            },
        }

    def estimate_request_cost(self, batch) -> float:
        return float(self.action_horizon * self.action_dim * batch.num_inference_steps)


def register():
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=UnifoLMWMASamplingParams,
        pipeline_config_cls=UnifoLMWMAPipelineConfig,
        hf_model_paths=["unitreerobotics/UnifoLM-WMA-0-Dual"],
        model_detectors=[
            lambda hf_id: "unifolm-wma-0" in hf_id.lower(),
            lambda hf_id: "unifolm_wma" in hf_id.lower(),
        ],
    )
