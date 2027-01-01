# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams


def _validate_observation_layout(
    observation: dict[str, Any],
    embodiment,
    *,
    state_dims: dict[str, int],
    state_history_length: int,
) -> None:
    """Reject a request whose keys, frame counts or state widths do not fit the embodiment."""
    video = observation.get("video")
    state = observation.get("state")
    if not isinstance(video, dict) or not isinstance(state, dict):
        raise ValueError(
            "observation.video and observation.state must be objects keyed by the "
            f"embodiment's keys; {embodiment.tag!r} needs video "
            f"{list(embodiment.video_keys)} and state {list(embodiment.state_keys)}"
        )
    for name, given, needed in (
        ("video", video, embodiment.video_keys),
        ("state", state, embodiment.state_keys),
    ):
        missing = [key for key in needed if key not in given]
        if missing:
            raise ValueError(
                f"observation.{name} is missing {missing} for embodiment {embodiment.tag!r}"
            )
    num_frames = len(embodiment.video_delta_indices)
    for key in embodiment.video_keys:
        if len(video[key]) != num_frames:
            raise ValueError(
                f"observation.video[{key!r}] needs {num_frames} frames (oldest "
                f"first, offsets {list(embodiment.video_delta_indices)}), got {len(video[key])}"
            )
    for key, dim in state_dims.items():
        size = np.size(state[key])
        if size != state_history_length * dim:
            raise ValueError(
                f"observation.state[{key!r}] needs {state_history_length * dim} "
                f"values, got {size}"
            )


@dataclass
class Gr00tN1d7SamplingParams(ActionSamplingParams):
    """Sampling parameters for GR00T N1.7 flow-matching action inference."""

    num_inference_steps: int = 4

    action_horizon: int = 40
    output_format: str = "list"
    return_timing: bool = True
    # Selects the observation layout and the embodiment-indexed projectors, so
    # requests for different embodiments must not share a batch.
    embodiment_tag: str | None = None

    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    noise: Any = field(default=None, metadata={"batch_sig_exclude": True})

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        observation = dict(self.observation or {})
        if self.prompt is not None:
            observation["prompt"] = self.prompt
        if self.noise is not None:
            observation["noise"] = self.noise
        if self.embodiment_tag is not None:
            observation["embodiment_tag"] = self.embodiment_tag

        extra["vla"] = {
            "observation": observation,
            "options": {
                "output_format": self.output_format,
                "return_timing": self.return_timing,
            },
        }
        return extra

    def _validate(self):
        super()._validate()
        if self.action_horizon <= 0:
            raise ValueError("action_horizon must be positive")
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        embodiment = pipeline_config.resolve_embodiment(self.embodiment_tag)
        # Warmup and the Python API's later-filled requests carry no observation.
        if self.observation is not None:
            _validate_observation_layout(
                self.observation,
                embodiment,
                state_dims=pipeline_config.state_key_dims.get(embodiment.tag, {}),
                state_history_length=pipeline_config.state_history_length,
            )

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "gr00t_n1d7_action"
        super()._set_output_file_name()
