# SPDX-License-Identifier: Apache-2.0
"""Quantile transforms over the last dimension of VLA states and actions."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Self

import torch


@dataclass(frozen=True, slots=True, eq=False)
class QuantileStats:
    """Resolved bounds. Use the recipe constructors to preserve training arithmetic."""

    _low: torch.Tensor
    _span: torch.Tensor
    _recipe: Literal["robotwin", "flux"]
    _clip: float | None = None

    @classmethod
    def robotwin(cls, q01: Sequence[float], q99: Sequence[float]) -> Self:
        # The reference reads JSON as float64, even for float32 model outputs.
        low = torch.tensor(q01, dtype=torch.float64, device="cpu")
        high = torch.tensor(q99, dtype=torch.float64, device="cpu")
        if low.ndim != 1 or not low.numel() or low.shape != high.shape:
            raise ValueError("Expected matching nonempty RoboTwin quantile vectors")
        if not (low.isfinite() & high.isfinite() & (low <= high)).all():
            raise ValueError("Expected finite RoboTwin quantiles with q01 <= q99")
        return cls(low, high - low + 1e-6, "robotwin")

    @classmethod
    def flux(
        cls,
        q01: Sequence[float],
        q99: Sequence[float],
        *,
        like: torch.Tensor,
        clip: float | None = None,
    ) -> Self:
        # FLUX resolves bounds in the input dtype before testing the span.
        low = torch.asarray(q01, dtype=like.dtype, device=like.device, copy=True)
        high = torch.as_tensor(q99, dtype=like.dtype, device=like.device)
        span = high - low
        return cls(
            low, torch.where(span > 1e-6, span, torch.ones_like(span)), "flux", clip
        )

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self._recipe == "robotwin":
            return (x - self._low) / self._span * 2 - 1
        value = 2.0 * (x - self._low) / self._span - 1.0
        return value if self._clip is None else value.clamp_(-self._clip, self._clip)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self._recipe == "robotwin":
            # Complete the affine step in model precision before promotion.
            return ((x + 1) / 2) * self._span + self._low
        return (x + 1.0) * self._span / 2.0 + self._low
