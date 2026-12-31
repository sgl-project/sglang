"""Patch-aligned image and video dimensions, independent of model input policy."""

import math


def round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def resize_to_pixel_budget(
    height: int,
    width: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
    *,
    num_frames: int = 1,
) -> tuple[int, int]:
    """Check the rounded grid, but scale from the original aspect ratio.

    The budget covers all frames. Callers handle extreme aspect ratios and
    decide whether to clamp or reject a side that rounds down to zero.
    """
    h = max(factor, round_by_factor(height, factor))
    w = max(factor, round_by_factor(width, factor))
    pixels = num_frames * h * w
    if pixels > max_pixels:
        beta = math.sqrt((num_frames * height * width) / max_pixels)
        return floor_by_factor(height / beta, factor), floor_by_factor(
            width / beta, factor
        )
    if pixels < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        return ceil_by_factor(height * beta, factor), ceil_by_factor(
            width * beta, factor
        )
    return h, w
