# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import normalize_quality


@dataclass
class Pi05SamplingParams(ActionSamplingParams):
    """Sampling parameters for Pi0.5 flow-matching action inference."""

    num_inference_steps: int = 10

    action_horizon: int = 50
    action_dim: int = 32
    output_format: str = "list"
    return_timing: bool = True
    enable_prefix_cache: bool = True
    enable_cuda_graph: bool = True
    quality: str = "lossless"

    state: Any = field(default=None, metadata={"batch_sig_exclude": True})
    images: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    image_masks: dict[str, bool] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    camera_order: list[str] | tuple[str, ...] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    noise: Any = field(default=None, metadata={"batch_sig_exclude": True})
    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    # Real-time chunking: {"actions": [rows, output_action_dim], "inference_delay": d}.
    # ``actions`` are the previous chunk's unexecuted rows, aligned to the new
    # chunk's first step, in the space and width the API returns; the first
    # ``inference_delay`` rows execute while this chunk is inferred.
    rtc_guidance: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        observation = dict(self.observation or {})
        if self.images is not None:
            observation["images"] = self.images
        if self.image_masks is not None:
            observation["image_masks"] = self.image_masks
        if self.state is not None:
            observation["state"] = self.state
        if self.camera_order is not None:
            observation["camera_order"] = tuple(self.camera_order)
        if self.prompt is not None:
            observation["prompt"] = self.prompt
        if self.noise is not None:
            observation["noise"] = self.noise

        extra["vla"] = {
            "observation": observation,
            "options": {
                "output_format": self.output_format,
                "return_timing": self.return_timing,
                "enable_prefix_cache": self.enable_prefix_cache,
                "enable_cuda_graph": self.enable_cuda_graph,
            },
        }
        if self.rtc_guidance is not None:
            extra["vla"]["rtc_guidance"] = self.rtc_guidance
        return extra

    def _validate(self):
        super()._validate()
        if not isinstance(self.quality, str):
            raise ValueError("quality must be a string")
        self.quality = normalize_quality(self.quality)
        if self.action_horizon <= 0:
            raise ValueError("action_horizon must be positive")
        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        if self.rtc_guidance is not None:
            if pipeline_config.enable_segmented_actions:
                raise ValueError("rtc_guidance does not support segmented actions")
            self.rtc_guidance = _parse_rtc_guidance(
                self.rtc_guidance,
                pipeline_config.output_action_dim,
                self.action_horizon,
            )
            if self.allow_dynamic_batching:
                raise ValueError("rtc_guidance requires allow_dynamic_batching=false")
            # Guidance runs only on the single-request action path.
            self.allow_dynamic_batching = False

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "pi05_action"
        super()._set_output_file_name()


def _parse_rtc_guidance(value: Any, width: int, horizon: int) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"actions", "inference_delay"}:
        raise ValueError(
            "rtc_guidance must be an object with exactly actions and inference_delay"
        )
    actions = value["actions"]
    if not isinstance(actions, (list, tuple, np.ndarray)):
        raise ValueError("rtc_guidance.actions must be an array of action rows")
    try:
        actions = np.asarray(actions, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("rtc_guidance.actions must be numeric") from exc
    if (
        actions.ndim != 2
        or actions.shape[1] != width
        or not 1 <= actions.shape[0] <= horizon
        or not np.isfinite(actions).all()
    ):
        raise ValueError(
            f"rtc_guidance.actions must be finite rows [1..{horizon}, {width}], "
            "in the space and width the API returns"
        )
    delay = value["inference_delay"]
    if type(delay) is not int or not 0 <= delay <= actions.shape[0]:
        raise ValueError(
            "rtc_guidance.inference_delay must be an integer in [0, len(actions)]"
        )
    return {"actions": actions, "inference_delay": delay}
