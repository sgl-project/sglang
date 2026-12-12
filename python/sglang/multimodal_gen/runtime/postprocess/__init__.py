# SPDX-License-Identifier: Apache-2.0
"""Frame postprocessing and output encoding for SGLang diffusion pipelines."""

from importlib import import_module

__all__ = [
    "FrameInterpolator",
    "interpolate_video_frames",
    "ImageUpscaler",
    "batch_upscale_frames",
    "upscale_frames",
]


def __getattr__(name: str):
    # PNG output does not need the torch-based interpolation or upscaling modules.
    if name not in __all__:
        raise AttributeError(name)
    module = (
        "rife_interpolator"
        if name in {"FrameInterpolator", "interpolate_video_frames"}
        else "realesrgan_upscaler"
    )
    return getattr(import_module(f".{module}", __name__), name)
