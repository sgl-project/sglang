# SPDX-License-Identifier: Apache-2.0
"""Turn decoded Marigold-style predictions into material map pixels.

The formulas are ComfyUI's ``MarigoldV2PostProcess`` and ``SaveImageAdvanced``
(PNG path), applied to decoded frames in [0, 1] with channels on dim 1:
https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy_extras/nodes_marigold.py
https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy_extras/nodes_images.py
"""

import torch
import torch.nn.functional as F

MARIGOLD_PREDICTIONS = ("albedo", "normals", "depth", "none")
OUTPUT_CHANNELS = ("rgb", "grayscale")
OUTPUT_BIT_DEPTHS = (8, 16)


def marigold_postprocess(frames: torch.Tensor, prediction: str) -> torch.Tensor:
    if prediction == "none":
        return frames
    if prediction == "albedo":
        # the decoder emits linear RGB; encode it with the sRGB transfer function
        return torch.where(
            frames <= 0.0031308,
            frames * 12.92,
            1.055 * frames.clamp(min=0.0031308) ** (1.0 / 2.4) - 0.055,
        )
    if prediction == "normals":
        return (F.normalize(frames * 2.0 - 1.0, dim=1) + 1.0) * 0.5
    if prediction == "depth":
        # normalized per image, with the nearest point brightest
        depth = frames.mean(dim=1, keepdim=True)
        reduce_dims = tuple(range(1, depth.ndim))
        lo = depth.amin(dim=reduce_dims, keepdim=True)
        hi = depth.amax(dim=reduce_dims, keepdim=True)
        normalized = (hi - depth) / (hi - lo).clamp(min=1e-6)
        return normalized.expand(-1, 3, *(-1,) * (depth.ndim - 2))
    raise ValueError(
        f"Unsupported marigold prediction {prediction!r}; "
        f"supported: {MARIGOLD_PREDICTIONS}"
    )


def format_map_pixels(
    frames: torch.Tensor, *, channels: str, bit_depth: int
) -> torch.Tensor:
    """Apply the channel layout and bit depth the map is saved with."""
    if channels == "grayscale" and frames.shape[1] in (3, 4):
        # Rec. 601 luma weights
        frames = (
            0.299 * frames[:, 0:1] + 0.587 * frames[:, 1:2] + 0.114 * frames[:, 2:3]
        )
    if bit_depth == 16:
        # Integer frames reach the encoder unchanged; float ones are saved 8-bit.
        return (frames * 65535.0).clamp(0, 65535.0).to(torch.int32).to(torch.uint16)
    return frames
