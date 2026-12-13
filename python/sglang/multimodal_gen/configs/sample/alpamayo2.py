# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass, field
from typing import Any

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams


@dataclass
class Alpamayo2SamplingParams(ActionSamplingParams):
    """Sampling parameters of Alpamayo 2 Super.

    ``None`` keeps the release defaults: temperature 0.6, top-p 0.98, at most
    256 reasoning tokens and 10 flow-matching steps.
    """

    num_inference_steps: int | None = None
    seed: int | list[int] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_generation_length: int | None = None
    num_traj_samples: int = 1
    output_format: str = "list"
    return_timing: bool = True
    images: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        observation = dict(self.observation or {})
        if self.images is not None:
            observation["images"] = self.images
        extra["alpamayo2"] = {
            "observation": observation,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "max_generation_length": self.max_generation_length,
                "num_traj_samples": self.num_traj_samples,
                "output_format": self.output_format,
                "return_timing": self.return_timing,
            },
        }
        return extra

    def _adjust(self, server_args):
        super()._adjust(server_args)
        config = server_args.pipeline_config
        if self.num_inference_steps is None:
            self.num_inference_steps = config.default_num_inference_steps
        if self.seed is None:
            self.seed = config.inference_seed
        if self.num_traj_samples > config.max_trajectory_samples:
            raise ValueError(
                f"num_traj_samples must be at most {config.max_trajectory_samples}"
            )

    def _validate(self):
        steps, seed = self.num_inference_steps, self.seed
        # None selects the release defaults; the base checks need ints.
        self.num_inference_steps = 1 if steps is None else steps
        self.seed = 0 if seed is None else seed
        try:
            super()._validate()
        finally:
            self.num_inference_steps, self.seed = steps, seed
        if isinstance(seed, list) and len(seed) != 1:
            raise ValueError("Alpamayo 2 takes one seed per request")
        if self.num_outputs_per_prompt != 1:
            raise ValueError("use num_traj_samples for several trajectories")
        if (
            isinstance(self.num_traj_samples, bool)
            or not isinstance(self.num_traj_samples, int)
            or self.num_traj_samples < 1
        ):
            raise ValueError("num_traj_samples must be a positive int")
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be a finite non-negative number")
        if self.top_p is not None and (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k is not None and (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 1
        ):
            raise ValueError("top_k must be a positive int")
        if self.max_generation_length is not None and (
            isinstance(self.max_generation_length, bool)
            or not isinstance(self.max_generation_length, int)
            or not 1 <= self.max_generation_length <= 4096
        ):
            raise ValueError("max_generation_length must be an int in [1, 4096]")

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "alpamayo2"
        super()._set_output_file_name()
