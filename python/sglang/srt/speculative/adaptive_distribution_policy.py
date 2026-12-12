"""Distribution-aware adaptive speculative decoding policy.

Extends SGLang's adaptive speculative decoding policy interface to decide
batch-level candidate steps using the rolling per-request accept-length
distribution (quantiles and wasted-draft tail) instead of only the scalar
batch-mean EMA.

This policy selects among the pre-built ``SpecRuntimeState`` tiers managed by
``AdaptiveController``, preserving full compatibility with per-step CUDA graphs
without introducing extra decode-path GPU-to-CPU synchronization.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass

from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

_FLOAT_EPS = 1e-12


def _validate_int(name: str, value: object, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(
            f"Distribution policy config '{name}' must be an int >= {min_value}, "
            f"got {value!r}"
        )
    return value


def _validate_float(
    name: str,
    value: object,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Distribution policy config '{name}' must be a finite number, "
            f"got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(
            f"Distribution policy config '{name}' must be finite, got {value!r}"
        )
    if min_value is not None:
        if (exclusive_min and val <= min_value) or (
            not exclusive_min and val < min_value
        ):
            op = ">" if exclusive_min else ">="
            raise ValueError(
                f"Distribution policy config '{name}' must be {op} {min_value}, "
                f"got {value!r}"
            )
    if max_value is not None and val > max_value:
        raise ValueError(
            f"Distribution policy config '{name}' must be <= {max_value}, got {value!r}"
        )
    return val


def _linear_quantile(sorted_values: list[int], q: float) -> float:
    """Compute the Type-7 linear-interpolated quantile over a non-empty sorted list."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    weight = pos - lo
    return sorted_values[lo] + weight * (sorted_values[hi] - sorted_values[lo])


@dataclass(frozen=True)
class AcceptLengthDistribution:
    """Summary of recent per-request accepted draft counts in a BS slot."""

    sample_count: int
    mean: float
    p25: float
    p50: float
    p75: float
    p90: float
    target_quantile_value: float
    wasted_draft_ratio: float
    tail_waste_ratio: float


class DistributionAdaptiveStepSlot:
    """Tracks per-request accept-length distributions and adapts ``num_steps``.

    Unlike :class:`AdaptiveStepSlot`, which collapses each verify batch into a
    single arithmetic mean and smooths it with an EMA, this slot retains a
    rolling window of per-request accept counts and makes tier decisions from:

    1. A configurable empirical quantile (default ``target_quantile=0.5``,
       median) that resists skew from minority easy or hard requests.
    2. A wasted-draft tail guard: the fraction of per-request observations
       wasting at least ``tail_waste_threshold`` of their drafted tokens.
       When that tail exceeds ``max_tail_waste_ratio`` the slot steps down even
       if the median sits above the drop threshold; when it exceeds
       ``max_upshift_tail_waste_ratio`` the slot blocks upshifts.
    3. A cooldown after tail-waste downshifts to prevent rapid limit-cycle
       chattering on bimodal batches.
    """

    def __init__(self, initial_steps: int, cfg: dict):
        candidates = sorted(set(cfg["candidate_steps"]))
        if not candidates:
            raise ValueError("candidate_steps must have at least 1 value")
        self.candidate_steps = candidates

        self.window_batches = _validate_int(
            "window_batches", cfg.get("window_batches", 8), 1
        )
        self.target_quantile = _validate_float(
            "target_quantile",
            cfg.get("target_quantile", 0.5),
            min_value=0.0,
            max_value=1.0,
        )
        self.tail_waste_threshold = _validate_float(
            "tail_waste_threshold",
            cfg.get("tail_waste_threshold", 0.75),
            min_value=0.0,
            max_value=1.0,
            exclusive_min=True,
        )
        self.max_tail_waste_ratio = _validate_float(
            "max_tail_waste_ratio",
            cfg.get("max_tail_waste_ratio", 0.45),
            min_value=0.0,
            max_value=1.0,
            exclusive_min=True,
        )
        default_upshift_guard = min(0.25, self.max_tail_waste_ratio)
        self.max_upshift_tail_waste_ratio = _validate_float(
            "max_upshift_tail_waste_ratio",
            cfg.get("max_upshift_tail_waste_ratio", default_upshift_guard),
            min_value=0.0,
            max_value=self.max_tail_waste_ratio,
        )
        self.tail_waste_cooldown_updates = _validate_int(
            "tail_waste_cooldown_updates",
            cfg.get("tail_waste_cooldown_updates", 2),
            0,
        )
        self.update_interval = _validate_int(
            "update_interval", cfg.get("update_interval", 5), 1
        )
        self.warmup_batches = _validate_int(
            "warmup_batches", cfg.get("warmup_batches", 10), 0
        )
        self.down_hysteresis = _validate_float(
            "down_hysteresis", cfg.get("down_hysteresis", -0.25)
        )
        self.up_hysteresis = _validate_float(
            "up_hysteresis", cfg.get("up_hysteresis", 0.0)
        )
        self.ceiling_coeff = _validate_float(
            "ceiling_coeff", cfg.get("ceiling_coeff", 0), min_value=0.0
        )

        if initial_steps in self.candidate_steps:
            self.current_steps = initial_steps
        else:
            self.current_steps = self.candidate_steps[len(self.candidate_steps) // 2]

        self._window: deque[tuple[int, tuple[int, ...]]] = deque(
            maxlen=self.window_batches
        )
        self._batch_count = 0
        self._upshift_cooldown = 0
        self.last_distribution: AcceptLengthDistribution | None = None

    def update(self, num_correct_drafts_per_req: list[int]) -> bool:
        """Record per-request accept counts and return True if steps changed."""
        if not num_correct_drafts_per_req:
            return False

        if self.current_steps > 0:
            samples = tuple(max(0, int(v)) for v in num_correct_drafts_per_req)
            self._window.append((self.current_steps, samples))
            self.last_distribution = self.get_distribution_stats()

        self._batch_count += 1
        if self._batch_count <= self.warmup_batches:
            return False

        if (self._batch_count - self.warmup_batches) % self.update_interval != 0:
            return False

        return self._recompute_params()

    def get_distribution_stats(self) -> AcceptLengthDistribution | None:
        """Compute empirical quantiles and wasted-draft tail over the rolling window."""
        if not self._window:
            return None

        all_samples: list[int] = []
        total_proposed = 0
        total_wasted = 0
        tail_waste_count = 0

        for proposed, batch_samples in self._window:
            for accepted in batch_samples:
                all_samples.append(accepted)
                wasted = max(0, proposed - accepted)
                total_proposed += proposed
                total_wasted += wasted
                if proposed > 0 and (
                    wasted / proposed >= self.tail_waste_threshold - _FLOAT_EPS
                ):
                    tail_waste_count += 1

        if not all_samples:
            return None

        all_samples.sort()
        n = len(all_samples)
        return AcceptLengthDistribution(
            sample_count=n,
            mean=sum(all_samples) / n,
            p25=_linear_quantile(all_samples, 0.25),
            p50=_linear_quantile(all_samples, 0.50),
            p75=_linear_quantile(all_samples, 0.75),
            p90=_linear_quantile(all_samples, 0.90),
            target_quantile_value=_linear_quantile(all_samples, self.target_quantile),
            wasted_draft_ratio=(
                total_wasted / total_proposed if total_proposed > 0 else 0.0
            ),
            tail_waste_ratio=tail_waste_count / n,
        )

    def _recompute_params(self) -> bool:
        """Recompute target steps from the rolling accept-length distribution."""
        old_steps = self.current_steps
        current_idx = self.candidate_steps.index(old_steps)
        old_idx = current_idx

        # Probe the smallest positive step after a zero-step nospec interval.
        if old_steps == 0:
            current_idx = min(current_idx + 1, len(self.candidate_steps) - 1)
            target = self.candidate_steps[current_idx]
            return self._apply_target_steps(
                old_steps, target, stats=None, tail_waste_triggered=False
            )

        stats = self.get_distribution_stats()
        if stats is None:
            return False

        effective_len = stats.target_quantile_value
        high_tail_waste = (
            stats.tail_waste_ratio >= self.max_tail_waste_ratio - _FLOAT_EPS
        )

        while current_idx > 0:
            prev_step = self.candidate_steps[current_idx - 1]
            drop_threshold = 0.5 if prev_step == 0 else prev_step - 0.5
            drop_threshold += self.down_hysteresis
            if effective_len <= drop_threshold:
                current_idx -= 1
            else:
                break

        moved_down = current_idx < old_idx
        if not moved_down and current_idx > 0 and high_tail_waste:
            current_idx -= 1
            moved_down = True
        tail_waste_triggered = moved_down and high_tail_waste

        if not moved_down:
            if self._upshift_cooldown > 0:
                self._upshift_cooldown -= 1
            elif (
                stats.tail_waste_ratio <= self.max_upshift_tail_waste_ratio + _FLOAT_EPS
                and stats.tail_waste_ratio < self.max_tail_waste_ratio - _FLOAT_EPS
            ):
                while current_idx < len(self.candidate_steps) - 1:
                    current_step = self.candidate_steps[current_idx]
                    rise_threshold = current_step - 0.5 + self.up_hysteresis
                    if effective_len > rise_threshold:
                        current_idx += 1
                    else:
                        break

        target = self.candidate_steps[current_idx]
        if self.ceiling_coeff > 0:
            ceiling = max(1, math.ceil(effective_len * self.ceiling_coeff))
            if target > ceiling and target <= old_steps:
                while current_idx > 0 and self.candidate_steps[current_idx] > ceiling:
                    current_idx -= 1
                target = self.candidate_steps[current_idx]

        return self._apply_target_steps(
            old_steps, target, stats=stats, tail_waste_triggered=tail_waste_triggered
        )

    def _apply_target_steps(
        self,
        old_steps: int,
        target: int,
        *,
        stats: AcceptLengthDistribution | None,
        tail_waste_triggered: bool,
    ) -> bool:
        if target == old_steps:
            return False

        self.current_steps = target
        # Clear observations collected under the old step ceiling so right-censored
        # samples from the previous tier do not bias the newly activated tier.
        self._window.clear()
        if tail_waste_triggered:
            self._upshift_cooldown = self.tail_waste_cooldown_updates
        elif old_steps == 0:
            self._upshift_cooldown = 0

        if stats is not None:
            log_info_on_rank0(
                logger,
                f"Adaptive spec (distribution) params updated: "
                f"steps {old_steps} -> {target} "
                f"(q={stats.target_quantile_value:.2f}, p50={stats.p50:.2f}, "
                f"p90={stats.p90:.2f}, tail_waste={stats.tail_waste_ratio:.2f}, "
                f"wasted_ratio={stats.wasted_draft_ratio:.2f}, n={stats.sample_count})",
            )
        else:
            log_info_on_rank0(
                logger,
                f"Adaptive spec (distribution) params updated: "
                f"steps {old_steps} -> {target} (nospec probe)",
            )
        return True


class DistributionAdaptiveSpecPolicy(AdaptiveSpeculativeParams):
    """BS-routed adaptive policy backed by :class:`DistributionAdaptiveStepSlot`."""

    def _create_slot(
        self, initial_steps: int, cfg: dict
    ) -> DistributionAdaptiveStepSlot:
        return DistributionAdaptiveStepSlot(initial_steps=initial_steps, cfg=cfg)

    def get_distribution_stats(
        self, batch_size: int
    ) -> AcceptLengthDistribution | None:
        """Return rolling distribution stats for the slot routed by *batch_size*."""
        return self._route(batch_size).get_distribution_stats()
