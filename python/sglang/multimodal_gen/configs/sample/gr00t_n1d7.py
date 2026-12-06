# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams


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
        pipeline_config.resolve_embodiment(self.embodiment_tag)

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "gr00t_n1d7_action"
        super()._set_output_file_name()
