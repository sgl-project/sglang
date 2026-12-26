# SPDX-License-Identifier: Apache-2.0
"""Online GPU execution-time predictor for multi-robot action batches."""

from __future__ import annotations

import math


class GpuTimePredictor:
    """Predict action batch GPU time from completed batch timings.

    Tracks an exponential moving average per ``(batch_size, num_steps)`` bucket.
    Cold-start capture spikes (such as lazy CUDA graph capture) are clamped on
    arrival and replaced immediately by the first steady-state sample.
    For unseen step counts, fits a non-negative affine VLA latency model
    ``prefix_ms + step_ms * num_steps`` once two or more step counts have been
    observed, and scales across batch sizes with sub-linear growth.
    """

    def __init__(
        self,
        *,
        initial_ms: float = 50.0,
        ema_alpha: float = 0.25,
        batch_slope: float = 0.35,
        max_buckets: int = 256,
        max_step_up_ratio: float = 2.0,
        fixed_overhead_fraction: float = 0.4,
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
        if not math.isfinite(fixed_overhead_fraction) or not (
            0.0 <= fixed_overhead_fraction <= 1.0
        ):
            raise ValueError(
                "fixed_overhead_fraction must be in [0, 1], "
                f"got {fixed_overhead_fraction!r}"
            )

        self.initial_ms = float(initial_ms)
        self.ema_alpha = float(ema_alpha)
        self.batch_slope = float(batch_slope)
        self.max_buckets = int(max_buckets)
        self.max_step_up_ratio = float(max_step_up_ratio)
        self.fixed_overhead_fraction = float(fixed_overhead_fraction)
        self._estimates: dict[tuple[int, int], float] = {}
        self._counts: dict[tuple[int, int], int] = {}
        self._clamped_first: set[tuple[int, int]] = set()
        self._pending_spikes: dict[tuple[int, int], float] = {}

    def _batch_scale(self, batch_size: int) -> float:
        return 1.0 + self.batch_slope * (batch_size - 1)

    def _has_steady_estimates(self) -> bool:
        return any(k not in self._clamped_first for k in self._estimates)

    def _steady_estimates(self) -> dict[tuple[int, int], float]:
        steady = {
            k: v for k, v in self._estimates.items() if k not in self._clamped_first
        }
        return steady if steady else self._estimates

    def _store_new_bucket(
        self, key: tuple[int, int], value: float, *, count: int = 1
    ) -> None:
        if len(self._estimates) >= self.max_buckets:
            oldest = next(iter(self._estimates))
            self._estimates.pop(oldest, None)
            self._counts.pop(oldest, None)
            self._clamped_first.discard(oldest)
            self._pending_spikes.pop(oldest, None)
        self._estimates[key] = value
        self._counts[key] = count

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
        elapsed = float(elapsed_ms)
        prev = self._estimates.get(key)
        if prev is None:
            baseline = self.predict_ms(batch_size, num_steps)
            cap = baseline * self.max_step_up_ratio
            clamped = elapsed > cap
            if clamped and self._has_steady_estimates():
                # Avoid poisoning a newly seen shape (e.g. lazy bs>=2 CUDA graph
                # capture) with 2x baseline; accept only if confirmed on a 2nd run.
                prev_spike = self._pending_spikes.pop(key, None)
                if prev_spike is None:
                    if len(self._pending_spikes) >= self.max_buckets:
                        self._pending_spikes.pop(next(iter(self._pending_spikes)), None)
                    self._pending_spikes[key] = elapsed
                    return
                self._store_new_bucket(key, min(prev_spike, elapsed), count=2)
                return
            self._pending_spikes.pop(key, None)
            sample = cap if clamped else elapsed
            self._store_new_bucket(key, sample, count=1)
            if clamped:
                self._clamped_first.add(key)
                self._pending_spikes[key] = elapsed
        else:
            cap = prev * self.max_step_up_ratio
            clamped = elapsed > cap
            if key in self._clamped_first:
                prev_spike = self._pending_spikes.pop(key, None)
                self._clamped_first.discard(key)
                if not clamped:
                    # Replace cold-start placeholder immediately on first steady sample.
                    self._estimates[key] = elapsed
                else:
                    # Two consecutive slow samples confirm a genuinely slow model.
                    self._estimates[key] = (
                        min(prev_spike, elapsed) if prev_spike is not None else elapsed
                    )
            else:
                sample = cap if clamped else elapsed
                self._estimates[key] = (
                    self.ema_alpha * sample + (1.0 - self.ema_alpha) * prev
                )
            self._counts[key] = self._counts.get(key, 0) + 1

    def _fit_affine_step_model(self) -> tuple[float, float] | None:
        """Fit batch-1 ``(prefix_ms, step_ms)`` across distinct observed step counts."""
        by_steps: dict[int, list[float]] = {}
        for (bs, s), ms in self._steady_estimates().items():
            # Prefer exact batch-1 observations; otherwise normalize by batch scale.
            by_steps.setdefault(s, []).append(ms / self._batch_scale(bs))
        if len(by_steps) < 2:
            return None
        points = sorted((float(s), sum(vs) / len(vs)) for s, vs in by_steps.items())
        n = len(points)
        mean_x = sum(x for x, _ in points) / n
        mean_y = sum(y for _, y in points) / n
        var_x = sum((x - mean_x) ** 2 for x, _ in points)
        if var_x <= 0.0:
            return None
        cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in points)
        step_ms = max(0.0, cov_xy / var_x)
        prefix_ms = max(0.0, mean_y - step_ms * mean_x)
        if prefix_ms == 0.0 and step_ms == 0.0:
            return None
        return prefix_ms, step_ms

    def predict_ms(self, batch_size: int, num_steps: int) -> float:
        """Return predicted GPU time in ms for a batch of size and step count."""
        bs = max(1, int(batch_size))
        steps = max(1, int(num_steps))
        direct = self._estimates.get((bs, steps))
        if direct is not None:
            return direct
        if not self._estimates:
            return self.initial_ms * self._batch_scale(bs)

        source = self._steady_estimates()
        # If this exact step count was observed at another batch size, scale by batch size.
        same_step_keys = [k for k in source if k[1] == steps]
        if same_step_keys:
            ref_bs, _ = min(same_step_keys, key=lambda k: abs(k[0] - bs))
            ref_ms = source[(ref_bs, steps)]
            bs_ratio = self._batch_scale(bs) / self._batch_scale(ref_bs)
            return max(1e-3, ref_ms * bs_ratio)

        # If 2+ step counts were observed, use the fitted affine VLA latency model.
        affine = self._fit_affine_step_model()
        if affine is not None:
            prefix_ms, step_ms = affine
            return max(1e-3, (prefix_ms + step_ms * steps) * self._batch_scale(bs))

        # Single observed step count: damped affine scaling preserves fixed vision/prefix cost.
        best_key = min(
            source,
            key=lambda k: (
                abs(math.log(steps / k[1])) + 0.5 * abs(math.log(bs / k[0])),
                abs(k[0] - bs),
                abs(k[1] - steps),
            ),
        )
        ref_bs, ref_steps = best_key
        ref_ms = source[best_key]
        step_ratio = self.fixed_overhead_fraction + (
            1.0 - self.fixed_overhead_fraction
        ) * (steps / ref_steps)
        bs_ratio = self._batch_scale(bs) / self._batch_scale(ref_bs)
        return max(1e-3, ref_ms * step_ratio * bs_ratio)

    def bucket_count(self, batch_size: int, num_steps: int) -> int:
        return self._counts.get((int(batch_size), int(num_steps)), 0)
