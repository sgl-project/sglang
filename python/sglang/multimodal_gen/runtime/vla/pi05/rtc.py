# SPDX-License-Identifier: Apache-2.0
"""Inference-time real-time chunking (RTC) guidance for pi0.5 flow matching.

The previous chunk's unexecuted actions guide the new chunk while it denoises,
so the overlap blends into the new plan instead of jumping at the boundary.

This follows LeRobot's ``RTCProcessor.denoise_step`` (guided mode, LINEAR
schedule). There the velocity is computed before ``x_t`` requires grad, so the
autograd call returns the weighted error itself and never differentiates
through the denoiser. This module computes that correction directly. It needs
no autograd, so it runs under ``torch.inference_mode`` like the rest of the
pipeline. It is not the full RTC paper algorithm, which backpropagates the
error through the denoiser.

Time follows SGLang and OpenPI: ``t`` goes from 1 (noise) to 0 (actions), the
velocity is ``noise - actions``, and ``x_t - t * v`` predicts the actions.
Guidance rows are in the policy's normalized model space, the same space as
the actions SGLang returns for pi0.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

DEFAULT_MAX_GUIDANCE_WEIGHT = 10.0


def rtc_prefix_weights(
    inference_delay: int,
    execution_horizon: int,
    total: int,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """LeRobot's LINEAR prefix schedule, shape ``[total]``.

    Ones over the first ``inference_delay`` rows, a strictly decreasing ramp
    up to ``execution_horizon``, and zeros after it.
    """
    for name, value in (
        ("inference_delay", inference_delay),
        ("execution_horizon", execution_horizon),
        ("total", total),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    start = min(inference_delay, execution_horizon)
    weights = torch.zeros(total, dtype=torch.float32)
    weights[: min(start, total)] = 1.0
    ramp = min(execution_horizon, total) - start
    if ramp > 0:
        weights[start : start + ramp] = torch.linspace(1, 0, ramp + 2)[1:-1]
    return weights.to(device) if device is not None else weights


def rtc_guidance_weight(time: float, max_guidance_weight: float) -> float:
    """LeRobot's guidance strength for SGLang time ``t`` (1 = noise)."""
    tau = 1.0 - float(time)
    one_minus_tau_sq = (1.0 - tau) ** 2
    if tau <= 0.0:
        return float(max_guidance_weight)
    inv_r2 = (
        (one_minus_tau_sq + tau**2) / one_minus_tau_sq
        if one_minus_tau_sq > 0
        else math.inf
    )
    weight = ((1.0 - tau) / tau) * inv_r2
    if math.isnan(weight):
        weight = 0.0
    return min(weight, float(max_guidance_weight))


@dataclass(frozen=True)
class Pi05RTCGuidance:
    """Guidance for one denoise call.

    ``actions`` holds the previous chunk's unexecuted rows aligned to the new
    chunk's first row, shape ``[batch, rows, columns]``. ``rows`` sets the
    execution horizon. ``columns`` may be fewer than the model's padded action
    width. Like LeRobot, the missing columns are zero-padded and still guided,
    which matches the zero-padded actions pi0.5 trains on.
    """

    actions: torch.Tensor
    inference_delay: int
    max_guidance_weight: float = DEFAULT_MAX_GUIDANCE_WEIGHT

    def __post_init__(self):
        if not isinstance(self.actions, torch.Tensor) or self.actions.ndim != 3:
            raise ValueError("RTC guidance actions must be [batch, rows, columns]")
        if self.actions.shape[1] == 0 or self.actions.shape[2] == 0:
            raise ValueError("RTC guidance actions must be nonempty")
        if not torch.isfinite(self.actions).all():
            raise ValueError("RTC guidance actions must be finite")
        delay = self.inference_delay
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ValueError("RTC inference_delay must be a nonnegative integer")
        if delay > self.actions.shape[1]:
            raise ValueError("RTC inference_delay exceeds the guidance rows")
        weight = self.max_guidance_weight
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("RTC max_guidance_weight must be positive and finite")

    @property
    def execution_horizon(self) -> int:
        return self.actions.shape[1]

    def prepare(self, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad guidance to ``x_t`` and build the matching weights, once per request."""
        batch, horizon, width = x_t.shape
        rows, columns = self.actions.shape[1:]
        if self.actions.shape[0] != batch:
            raise ValueError("RTC guidance batch does not match the action batch")
        if rows > horizon or columns > width:
            raise ValueError("RTC guidance exceeds the policy action shape")
        target = x_t.new_zeros(x_t.shape)
        target[:, :rows, :columns] = self.actions.to(x_t.device, x_t.dtype)
        weights = (
            rtc_prefix_weights(self.inference_delay, rows, horizon, device=x_t.device)
            .to(x_t.dtype)[None, :, None]
            .expand(x_t.shape)
        )
        return target, weights


def rtc_guided_velocity(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    time: float,
    target: torch.Tensor,
    weights: torch.Tensor,
    guidance_weight: float,
) -> torch.Tensor:
    """Pull the predicted actions ``x_t - t * v`` toward the weighted target."""
    predicted = x_t - time * velocity
    return velocity - guidance_weight * (target - predicted) * weights


__all__ = [
    "DEFAULT_MAX_GUIDANCE_WEIGHT",
    "Pi05RTCGuidance",
    "rtc_guidance_weight",
    "rtc_guided_velocity",
    "rtc_prefix_weights",
]
