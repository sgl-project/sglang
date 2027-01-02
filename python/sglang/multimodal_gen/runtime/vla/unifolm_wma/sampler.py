# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 joint sampling of the video, the actions and the states."""

from collections.abc import Callable

import msgspec
import numpy as np
import torch
from diffusers import DDIMScheduler
from torch import Tensor

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import UnifoLMWMAArch

_TRAIN_STEPS = 1000
_BETA_START = 0.00085
_BETA_END = 0.012
# The video's x0 is rescaled by a factor falling from 1 at t = 0 to this from t = 399 on.
_RESCALE_END = 0.7
_RESCALE_RAMP_STEPS = 400


class UnifoLMWMANoise(msgspec.Struct, frozen=True):
    """All the standard normal noise of one request."""

    latent: Tensor  # [1, C, h, w], samples the image latent
    video: Tensor  # [1, C, T, h, w]
    action: Tensor  # [1, T, D]
    state: Tensor  # [1, T, D]
    steps: Tensor  # [N, 1, C, T, h, w], added to the video after each step


class JointSample(msgspec.Struct, frozen=True):
    video: Tensor
    actions: Tensor | None
    states: Tensor


def sample_noise(
    *, seed: int, num_inference_steps: int, arch: UnifoLMWMAArch
) -> UnifoLMWMANoise:
    generator = torch.Generator("cpu").manual_seed(seed)

    def draw(*shape: int) -> Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    latent_shape = (1, arch.latent_channels, *arch.latent_size)
    video_shape = (1, arch.latent_channels, arch.num_frames, *arch.latent_size)
    vector_shape = (1, arch.num_frames, arch.vector_dim)
    # The per-step noise is last, so the step count does not change the other draws.
    return UnifoLMWMANoise(
        latent=draw(*latent_shape),
        video=draw(*video_shape),
        action=draw(*vector_shape),
        state=draw(*vector_shape),
        steps=draw(num_inference_steps, *video_shape),
    )


def _alphas_cumprod() -> np.ndarray:
    betas = np.linspace(_BETA_START**0.5, _BETA_END**0.5, _TRAIN_STEPS) ** 2
    signal = np.sqrt(np.cumprod(1.0 - betas))
    # Shifted to zero terminal SNR, so the last alpha is exactly 0.
    signal = (signal - signal[-1]) * signal[0] / (signal[0] - signal[-1])
    return signal**2


def _rescale_factors() -> np.ndarray:
    factors = np.full(_TRAIN_STEPS, _RESCALE_END)
    factors[:_RESCALE_RAMP_STEPS] = np.linspace(1.0, _RESCALE_END, _RESCALE_RAMP_STEPS)
    return factors


class _StepCoefficients(msgspec.Struct, frozen=True):
    sqrt_alpha: float
    sqrt_one_minus_alpha: float
    rescale: float
    sqrt_alpha_prev: float
    direction: float
    sigma: float


def _step_coefficients(
    *, timestep: int, prev_timestep: int | None, alphas: np.ndarray, factors: np.ndarray
) -> _StepCoefficients:
    # The rounding to float32 below reproduces the original model's numbers.
    alpha = np.float32(alphas[timestep])
    # None marks the last step, whose rescale ratio is 1.
    if prev_timestep is None:
        alpha_prev = np.float32(alphas[0])
        rescale = 1.0
    else:
        alpha_prev = np.float32(alphas[prev_timestep])
        rescale = factors[prev_timestep] / factors[timestep]
    wide, wide_prev = float(alpha), float(alpha_prev)
    sigma = np.float32(((1 - wide_prev) / (1 - wide) * (1 - wide / wide_prev)) ** 0.5)
    # Zero on paper at the first step; float32 leaves a remainder of either sign.
    remainder = max(np.float32(1) - alpha_prev - sigma * sigma, np.float32(0))
    return _StepCoefficients(
        sqrt_alpha=float(np.float32(np.sqrt(alphas[timestep]))),
        sqrt_one_minus_alpha=float(np.float32(np.sqrt(1 - alphas[timestep]))),
        rescale=float(np.float32(rescale)),
        sqrt_alpha_prev=float(np.sqrt(alpha_prev)),
        direction=float(np.sqrt(remainder)),
        sigma=float(sigma),
    )


class VideoSchedule:
    """Stochastic v-prediction DDIM of the video latent."""

    def __init__(self, *, num_inference_steps: int):
        spaced = np.arange(num_inference_steps) * _TRAIN_STEPS / num_inference_steps
        self.timesteps: tuple[int, ...] = tuple(
            (np.round(_TRAIN_STEPS - spaced) - 1).astype(int).tolist()
        )
        alphas = _alphas_cumprod()
        factors = _rescale_factors()
        self._coefficients = tuple(
            _step_coefficients(
                timestep=timestep,
                prev_timestep=prev_timestep,
                alphas=alphas,
                factors=factors,
            )
            for timestep, prev_timestep in zip(
                self.timesteps, (*self.timesteps[1:], None)
            )
        )

    def step(
        self, *, index: int, sample: Tensor, velocity: Tensor, noise: Tensor
    ) -> Tensor:
        k = self._coefficients[index]
        x0 = k.sqrt_alpha * sample - k.sqrt_one_minus_alpha * velocity
        eps = k.sqrt_alpha * velocity + k.sqrt_one_minus_alpha * sample
        return (
            k.sqrt_alpha_prev * (x0 * k.rescale) + k.direction * eps + k.sigma * noise
        )


def _vector_scheduler(num_inference_steps: int) -> DDIMScheduler:
    scheduler = DDIMScheduler(
        num_train_timesteps=_TRAIN_STEPS,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="epsilon",
    )
    scheduler.set_timesteps(num_inference_steps)
    return scheduler


def joint_sample(
    *,
    predict: Callable[
        [Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor | None, Tensor]
    ],
    noise: UnifoLMWMANoise,
    num_inference_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> JointSample:
    """Denoise the three together.

    ``predict(video, actions, states, timestep)`` returns the video's velocity and the
    noise in the actions and in the states, or None for the actions to leave them out.
    """
    if len(noise.steps) != num_inference_steps:
        raise ValueError(
            f"The noise is for {len(noise.steps)} steps, but "
            f"num_inference_steps is {num_inference_steps}"
        )
    video = noise.video.to(device=device, dtype=dtype)
    actions = noise.action.to(device=device, dtype=dtype)
    states = noise.state.to(device=device, dtype=dtype)
    schedule = VideoSchedule(num_inference_steps=num_inference_steps)
    # A scheduler holds per-run state, so requests must not share one.
    action_scheduler = _vector_scheduler(num_inference_steps)
    state_scheduler = _vector_scheduler(num_inference_steps)
    for index, timestep in enumerate(schedule.timesteps):
        velocity, action_noise, state_noise = predict(
            video,
            actions,
            states,
            torch.full((len(video),), timestep, dtype=torch.long, device=device),
        )
        video = schedule.step(
            index=index,
            sample=video,
            velocity=velocity,
            noise=noise.steps[index].to(device=device, dtype=dtype),
        )
        # The video's timestep, with the scheduler's own previous-step rule.
        if action_noise is not None:
            actions = action_scheduler.step(action_noise, timestep, actions).prev_sample
        states = state_scheduler.step(state_noise, timestep, states).prev_sample
    return JointSample(
        video=video, actions=None if action_noise is None else actions, states=states
    )
