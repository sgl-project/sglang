# SPDX-License-Identifier: Apache-2.0
"""Host-side filter tables shared by image resize backends."""

import math
from functools import lru_cache

import numpy as np

_SUPPORT = {"lanczos": 3.0, "bicubic": 2.0, "bilinear": 1.0}
_PILLOW_PRECISION = 22


def _sinc(value: float) -> float:
    if value == 0.0:
        return 1.0
    angle = value * math.pi
    return math.sin(angle) / angle


def _lanczos(distance: float) -> float:
    if -3.0 <= distance < 3.0:
        return _sinc(distance) * _sinc(distance / 3.0)
    return 0.0


_lanczos_array = np.frompyfunc(_lanczos, 1, 1)


def _filter_weights(distance: np.ndarray, filter: str, reference: str) -> np.ndarray:
    """Evaluate each reference's filter in double, in its own operation order."""
    if filter == "lanczos":
        # Python's libm sin, as Pillow calls it; numpy may vectorize sin differently.
        return _lanczos_array(distance).astype(np.float64)
    x = np.abs(distance)
    if filter == "bilinear":
        return np.where(x < 1.0, 1.0 - x, 0.0)
    a = -0.5
    near = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if reference == "pillow":
        far = (((x - 5.0) * x + 8.0) * x - 4.0) * a
    else:
        far = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


@lru_cache(maxsize=512)
def resample_table(source: int, target: int, filter: str, reference: str):
    """Integer taps for one axis: int32 weights [target, taps], bounds, precision.

    Pillow quantizes normalized double weights to 22 fractional bits. Torchvision's
    CPU uint8 path (Pillow-SIMD) picks the largest precision that keeps every
    weight within int16 and quantizes to it. An unchanged axis is the identity.
    """
    if source == target:
        weights = np.full((target, 1), 1 << _PILLOW_PRECISION, dtype=np.int32)
        bounds = np.stack([np.arange(target), np.ones(target, dtype=np.int64)], 1)
        return weights, bounds.astype(np.int32), 1, _PILLOW_PRECISION
    scale = source / target
    filter_scale = max(scale, 1.0)
    support = _SUPPORT[filter] * filter_scale
    taps = math.ceil(support) * 2 + 1
    center = (np.arange(target, dtype=np.float64) + 0.5) * scale
    # C casts truncate toward zero; clamping afterwards matches both references.
    first = np.maximum(np.trunc(center - support + 0.5), 0.0).astype(np.int64)
    end = np.minimum(np.trunc(center + support + 0.5), source).astype(np.int64)
    count = np.clip(end - first, 0, taps)
    positions = first[:, None] + np.arange(taps)[None, :]
    distance = (positions.astype(np.float64) - center[:, None] + 0.5) * (
        1.0 / filter_scale
    )
    used = np.arange(taps)[None, :] < count[:, None]
    weights = np.where(used, _filter_weights(distance, filter, reference), 0.0)
    # Sequential double accumulation, as both C implementations sum.
    total = np.zeros(target, dtype=np.float64)
    for tap in range(taps):
        total = total + weights[:, tap]
    nonzero = total != 0.0
    weights = np.where(
        nonzero[:, None], weights / np.where(nonzero, total, 1.0)[:, None], weights
    )
    if reference == "pillow":
        precision = _PILLOW_PRECISION
    else:
        largest = float(weights.max(initial=0.0))
        precision = 0
        while precision < 22 and int(0.5 + largest * (1 << (precision + 1))) < 1 << 15:
            precision += 1
    scaled = weights * (1 << precision)
    quantized = np.where(scaled < 0.0, scaled - 0.5, scaled + 0.5).astype(np.int64)
    bounds = np.stack([first, count], 1)
    return quantized.astype(np.int32), bounds.astype(np.int32), taps, precision
