# SPDX-License-Identifier: Apache-2.0
"""Online GPU execution-time predictor for multi-robot action batches."""

from __future__ import annotations

import math


class GpuTimePredictor:
    """Predict action batch GPU time from completed batch timings.

    Tracks an exponential moving average per ``(batch_size, num_steps)`` bucket.
    For unseen buckets, scales from the nearest observed bucket by step count
    and sub-linear batch growth before falling back to ``initial_ms``.
    """

    def __init__(
        self,
        *,
        initial_ms: float = 50.0,
        ema_alpha: float = 0.25,
        batch_slope: float = 0.35,
        max_buckets: int = 256,
        max_step_up_ratio: float = 2.0,
    ) -> None:
        if not math.isfinite(initial_ms) or initial_ms <= 0:
            raise ValueError(
                f"initial_ms must be positive and finite, got {initial_ms!r}"
            )
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha!r}")
        if not math.isfinite(batch_slope) or batch_slope < 0:
            raise ValueError(
                f"batch_slope must be >= 0 and finite, got {batch_slope!r}"
            )
        if max_buckets < 1:
            raise ValueError(f"max_buckets must be >= 1, got {max_buckets!r}")
        if not math.isfinite(max_step_up_ratio) or max_step_up_ratio < 1.0:
            raise ValueError(
                f"max_step_up_ratio must be >= 1 and finite, got {max_step_up_ratio!r}"
            )

        self.initial_ms = float(initial_ms)
        self.ema_alpha = float(ema_alpha)
        self.batch_slope = float(batch_slope)
        self.max_buckets = int(max_buckets)
        self.max_step_up_ratio = float(max_step_up_ratio)
        self._estimates: dict[tuple[int, int], float] = {}
        self._counts: dict[tuple[int, int], int] = {}

    def observe(self, batch_size: int, num_steps: int, elapsed_ms: float) -> None:
        """Record one completed action batch duration in milliseconds."""
        if (
            batch_size < 1
            or num_steps < 1
            or not math.isfinite(elapsed_ms)
            or elapsed_ms <= 0
        ):
            return
        key = (int(batch_size), int(num_steps))
        prev = self._estimates.get(key)
        if prev is None:
            # Clamp single-batch cold-start spikes such as lazy CUDA graph capture.
            baseline = self.predict_ms(batch_size, num_steps)
            sample = min(float(elapsed_ms), baseline * self.max_step_up_ratio)
            if len(self._estimates) >= self.max_buckets:
                oldest = next(iter(self._estimates))
                self._estimates.pop(oldest, None)
                self._counts.pop(oldest, None)
            self._estimates[key] = sample
            self._counts[key] = 1
        else:
            sample = min(float(elapsed_ms), prev * self.max_step_up_ratio)
            self._estimates[key] = (
                self.ema_alpha * sample + (1.0 - self.ema_alpha) * prev
            )
            self._counts[key] = self._counts.get(key, 0) + 1

    def predict_ms(self, batch_size: int, num_steps: int) -> float:
        """Return predicted GPU time in ms for a batch of size and step count."""
        bs = max(1, int(batch_size))
        steps = max(1, int(num_steps))
        direct = self._estimates.get((bs, steps))
        if direct is not None:
            return direct
        if not self._estimates:
            scale = 1.0 + self.batch_slope * (bs - 1)
            return self.initial_ms * scale

        # Pick the closest observed bucket by relative step and batch distance.
        best_key = min(
            self._estimates,
            key=lambda k: (
                abs(math.log(steps / k[1])) + 0.5 * abs(math.log(bs / k[0])),
                abs(k[0] - bs),
                abs(k[1] - steps),
            ),
        )
        ref_bs, ref_steps = best_key
        ref_ms = self._estimates[best_key]
        step_ratio = steps / ref_steps
        bs_ratio = (1.0 + self.batch_slope * (bs - 1)) / (
            1.0 + self.batch_slope * (ref_bs - 1)
        )
        return max(1e-3, ref_ms * step_ratio * bs_ratio)

    def bucket_count(self, batch_size: int, num_steps: int) -> int:
        return self._counts.get((int(batch_size), int(num_steps)), 0)
