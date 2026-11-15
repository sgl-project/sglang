"""Energy accounting on top of any latency predictor, from a measured power calibration.

The calibration format and how to measure one are in the simulator guide
(docs/docs/advanced_features/sglang_simulator.mdx).

Example simulator configuration:
    "predictor": {
        "name": "ml",
        "database_path": "latency_model.pkl",
        "energy": {"calibration_path": "energy_calibration.json"}
    }
"""

from __future__ import annotations

import math
import os
from typing import Annotated, Any

import msgspec
from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES,
    extract_ml_features,
)

CALIBRATION_FORMAT_VERSION = 1
_LOG1P_PREFIX = "log1p_"

_NonNegative = Annotated[float, msgspec.Meta(ge=0)]


def _resolve_feature(name: str) -> tuple[int, bool] | None:
    """(index in ML_FEATURE_NAMES, apply log1p), or None if the name is unknown."""
    if name in ML_FEATURE_NAMES:
        return ML_FEATURE_NAMES.index(name), False
    base = name.removeprefix(_LOG1P_PREFIX)
    if base in ML_FEATURE_NAMES:
        return ML_FEATURE_NAMES.index(base), True
    return None


class PhasePowerModel(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Average power in watts, linear in named batch features."""

    intercept_w: float
    # Keys are ML_FEATURE_NAMES entries, optionally prefixed with "log1p_".
    coefficients_w: dict[str, float] = {}

    def __post_init__(self):
        unknown = sorted(n for n in self.coefficients_w if _resolve_feature(n) is None)
        if unknown:
            raise ValueError(
                f"unknown energy features {unknown}; use ML_FEATURE_NAMES, "
                f"optionally prefixed with '{_LOG1P_PREFIX}'"
            )

    def power_w(self, batch: ScheduleBatch) -> float:
        features = extract_ml_features(
            [req.extend_length for req in batch.reqs],
            [req.past_kv_length for req in batch.reqs],
            is_decode=batch.is_decode(),
        )
        power = self.intercept_w
        for name, weight in self.coefficients_w.items():
            index, use_log1p = _resolve_feature(name)
            value = features[index]
            power += weight * (math.log1p(value) if use_log1p else value)
        return power


class ActiveGapModel(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Power drawn at the start of a gap between steps, before the GPUs idle."""

    power_w: float
    max_s: _NonNegative


class EnergyCalibration(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Power of one model on one server instance; watts are totals over its GPUs."""

    format_version: int
    idle_power_w: _NonNegative
    prefill: PhasePowerModel
    decode: PhasePowerModel
    power_limit_w: float | None = None
    # None charges every gap at idle_power_w.
    active_gap: ActiveGapModel | None = None
    # Free-form measurement record, such as device, model and driver.
    provenance: dict[str, Any] = {}

    def __post_init__(self):
        if self.format_version != CALIBRATION_FORMAT_VERSION:
            raise ValueError(
                f"unsupported format_version {self.format_version}; "
                f"expected {CALIBRATION_FORMAT_VERSION}"
            )
        limit_w = math.inf if self.power_limit_w is None else self.power_limit_w
        if limit_w < self.idle_power_w:
            raise ValueError("power_limit_w must not be below idle_power_w")
        if self.active_gap is not None and not (
            self.idle_power_w <= self.active_gap.power_w <= limit_w
        ):
            raise ValueError(
                "active_gap.power_w must be between idle_power_w and power_limit_w"
            )

    @classmethod
    def from_file(cls, path: str) -> EnergyCalibration:
        # Same path handling as the ML predictor's database_path.
        with open(os.path.expandvars(os.path.expanduser(path)), "rb") as f:
            return msgspec.json.decode(f.read(), type=cls)

    def step_power_w(self, batch: ScheduleBatch) -> float:
        model = self.decode if batch.is_decode() else self.prefill
        power = max(model.power_w(batch), self.idle_power_w)
        return power if self.power_limit_w is None else min(power, self.power_limit_w)


class EnergyPredictor(InferTimePredictor):
    """Wraps a latency predictor and charges each step and each gap between steps.

    Gaps are counted from the first step's start to the last step's end.
    """

    def __init__(self, *, inner: InferTimePredictor, calibration: EnergyCalibration):
        super().__init__(inner.model, inner.hw, inner.config)
        self._inner = inner
        self._calibration = calibration
        self._clear()

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        return self._inner.predict_infer_time(batch)

    def predict_step(self, batches: tuple[ScheduleBatch, ...]) -> float:
        return self._inner.predict_step(batches)

    def record_step(
        self, batches: tuple[ScheduleBatch, ...], *, start: float, end: float
    ) -> None:
        self._inner.record_step(batches, start=start, end=end)
        # OFFLINE runs one attention-DP rank, so a step has one batch.
        (batch,) = batches
        step_s = end - start
        step_j = self._calibration.step_power_w(batch) * step_s
        if batch.is_decode():
            self._decode_j += step_j
        else:
            self._prefill_j += step_j
        self._busy_s += step_s
        # Steps run one after another, so no step starts before the last one ends.
        if self._last_end_s is not None and start > self._last_end_s:
            self._add_gap(start - self._last_end_s)
        self._last_end_s = end

    def get_metrics(self) -> dict:
        active_gap = self._calibration.active_gap
        active_gap_j = 0.0
        if active_gap is not None:
            active_gap_j = active_gap.power_w * self._active_gap_s
        idle_j = self._calibration.idle_power_w * self._idle_s
        busy_j = self._prefill_j + self._decode_j
        total_j = busy_j + active_gap_j + idle_j
        total_s = self._busy_s + self._active_gap_s + self._idle_s
        return {
            **self._inner.get_metrics(),
            "energy_total_j": total_j,
            "energy_busy_j": busy_j,
            "energy_active_gap_j": active_gap_j,
            "energy_idle_j": idle_j,
            "energy_prefill_j": self._prefill_j,
            "energy_decode_j": self._decode_j,
            "energy_busy_s": self._busy_s,
            "energy_active_gap_s": self._active_gap_s,
            "energy_idle_s": self._idle_s,
            "energy_avg_power_w": total_j / total_s if total_s else 0.0,
        }

    def reset_metrics(self) -> None:
        self._inner.reset_metrics()
        self._clear()

    def _add_gap(self, gap_s: float) -> None:
        active_gap = self._calibration.active_gap
        active_s = 0.0 if active_gap is None else min(gap_s, active_gap.max_s)
        self._active_gap_s += active_s
        self._idle_s += gap_s - active_s

    def _clear(self) -> None:
        self._prefill_j = 0.0
        self._decode_j = 0.0
        self._busy_s = 0.0
        self._active_gap_s = 0.0
        self._idle_s = 0.0
        self._last_end_s: float | None = None
