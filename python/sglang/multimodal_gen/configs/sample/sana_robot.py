# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams


@dataclass
class SanaRobotSamplingParams(ActionSamplingParams):
    """Sampling parameters for SANA-Robot-AR.

    ``num_inference_steps``, ``guidance_scale`` (classifier-free guidance of the video, 1 turns it off) and the
    ``seed`` of a new session default to the recipe of the served checkpoint.
    """

    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    seed: int | list[int] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    action_horizon: int | None = None
    action_dim: int | None = None
    output_format: str = "list"
    return_timing: bool = True
    images: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    state: Any = field(default=None, metadata={"batch_sig_exclude": True})
    observation: dict[str, Any] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        observation = dict(self.observation or {})
        if self.images is not None:
            observation["images"] = self.images
        if self.state is not None:
            observation["state"] = self.state
        if self.prompt is not None:
            observation["prompt"] = self.prompt
        extra["vla"] = {
            "observation": observation,
            "options": {
                "output_format": self.output_format,
                "return_timing": self.return_timing,
                "guidance_scale": self.guidance_scale,
            },
        }
        return extra

    def _adjust(self, server_args):
        super()._adjust(server_args)
        config = server_args.pipeline_config
        if self.observation is not None:
            missing = [
                f"{key} image"
                for key in config.image_keys
                if (self.images or {}).get(key) is None
            ]
            if self.state is None:
                missing.append(f"state ({len(config.state_slots)} values)")
            if missing:
                raise ValueError(f"SANA-Robot request is missing: {', '.join(missing)}")
            recipe = config.recipe
            allowed = {1, recipe.n_action_steps // recipe.video_frame_stride}
            counts = {_frame_count(self.images[key]) for key in config.image_keys}
            if len(counts) != 1 or not counts <= allowed:
                raise ValueError(
                    f"every camera needs the same number of frames, {sorted(allowed)} "
                    f"(the first call of a session one), got {sorted(counts)}"
                )
        if self.num_inference_steps is None:
            self.num_inference_steps = config.default_num_inference_steps
        if self.seed is None:
            self.seed = config.inference_seed

    def _validate(self):
        steps, seed = self.num_inference_steps, self.seed
        # None selects the checkpoint defaults; the base checks need ints.
        self.num_inference_steps = 1 if steps is None else steps
        self.seed = 0 if seed is None else seed
        try:
            super()._validate()
        finally:
            self.num_inference_steps, self.seed = steps, seed
        if isinstance(seed, list) and len(seed) != 1:
            raise ValueError("SANA-Robot takes one seed per request")
        if self.num_outputs_per_prompt != 1:
            raise ValueError("SANA-Robot returns one action chunk per request")
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")
        scale = self.guidance_scale
        if scale is not None and (
            isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale < 0
        ):
            raise ValueError(
                f"guidance_scale must be a non-negative number, got {scale!r}"
            )

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "sana_robot"
        super()._set_output_file_name()


def _frame_count(frames: Any) -> int:
    shape = np.shape(frames)
    return 1 if len(shape) == 3 else int(shape[0])
