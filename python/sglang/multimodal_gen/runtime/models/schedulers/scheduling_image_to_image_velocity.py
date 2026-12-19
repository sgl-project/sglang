# SPDX-License-Identifier: Apache-2.0
"""Euler scheduler for models that predict the velocity from a clean image latent.

Matches ComfyUI's ``img_to_img_velocity`` sampling: the model input is the image
latent itself (no noise is mixed in at any sigma) and the denoised estimate is
``sample - model_output``, with no sigma factor (``IMG_TO_IMG_VELOCITY``):
https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy/model_sampling.py#L121
"""

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin

from sglang.multimodal_gen.runtime.models.schedulers.base import BaseScheduler


class ImageToImageVelocityScheduler(BaseScheduler, ConfigMixin, SchedulerMixin):
    config_name = "scheduler_config.json"
    order = 1

    @register_to_config
    def __init__(self, num_train_timesteps: int = 1000):
        self.num_train_timesteps = num_train_timesteps
        self.timesteps = torch.tensor([], dtype=torch.float32)
        self.sigmas = torch.tensor([], dtype=torch.float32)
        self._step_index: int | None = None
        self._begin_index: int | None = None
        BaseScheduler.__init__(self)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: torch.device | str | None = None,
        sigmas: list[float] | None = None,
        **kwargs,
    ) -> None:
        if sigmas is None:
            raise ValueError("ImageToImageVelocityScheduler requires explicit sigmas")
        sigmas = torch.tensor(list(sigmas), dtype=torch.float32, device=device)
        if sigmas.numel() == 0 or bool((sigmas <= 0).any()):
            raise ValueError(f"sigmas must be positive, got {sigmas.tolist()}")
        self.timesteps = sigmas * self.num_train_timesteps
        # the schedule always ends on the clean sample
        self.sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
        self._step_index = None

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor | float,
        sample: torch.Tensor,
        return_dict: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor]:
        if self._step_index is None:
            self._step_index = self._begin_index or 0
        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]
        self._step_index += 1
        # Euler on d = (sample - denoised) / sigma with denoised = sample - model_output
        prev_sample = sample - model_output.to(sample.dtype) * (
            (sigma - sigma_next) / sigma
        ).to(sample.dtype)
        return (prev_sample,)

    def scale_model_input(
        self, sample: torch.Tensor, timestep: int | None = None
    ) -> torch.Tensor:
        return sample

    def set_shift(self, shift: float) -> None:
        # no sigma table to shift: the sigmas are always given explicitly
        pass

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index


EntryClass = ImageToImageVelocityScheduler
