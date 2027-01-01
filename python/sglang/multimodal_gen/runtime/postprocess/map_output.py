# SPDX-License-Identifier: Apache-2.0
"""Turn decoded Marigold V2 predictions into material map pixels.

Frames arrive in [0, 1] with channels on dim 1.

- albedo: the decoder predicts linear RGB (Marigold V2, ``RGBAlbedoPrediction``).
  PNG viewers read sRGB, so it is encoded with the sRGB transfer function of
  IEC 61966-2-1 rather than Marigold V2's gamma-2.2 approximation.
- normals: unit-length surface normals, stored as ``n * 0.5 + 0.5``
  (Marigold V2, ``FolderNormalizeSurfaceNormals`` and ``_normal_rgb``).
- depth: the decoder predicts normalized log depth repeated over RGB
  (Marigold V2 paper, Eq. 1). The channels are averaged, each image is
  rescaled to the full range, and the result is inverted so that the
  nearest point is brightest, as a top-down height map.

Marigold V2: https://arxiv.org/abs/2609.08084v1,
https://github.com/huawei-bayerlab/marigold-v2/blob/9926d93b0780de5f64bee20895b25a56a98ffbf8/marigoldv2/validation/folder_steps.py
"""

import torch

MARIGOLD_PREDICTIONS = ("albedo", "normals", "depth", "none")
OUTPUT_CHANNELS = ("rgb", "grayscale")
OUTPUT_BIT_DEPTHS = (8, 16)

# ITU-R BT.601 luma weights
_LUMA_WEIGHTS = (0.299, 0.587, 0.114)


def _linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    linear_segment = 12.92 * linear
    power_segment = 1.055 * linear.pow(1.0 / 2.4) - 0.055
    return torch.where(linear <= 0.0031308, linear_segment, power_segment)


def _encode_normals(frames: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    normals = frames * 2.0 - 1.0
    length = torch.linalg.vector_norm(normals, dim=1, keepdim=True)
    return normals / length.clamp_min(eps) * 0.5 + 0.5


def _depth_to_height(frames: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    depth = frames.mean(dim=1, keepdim=True)
    per_image = depth.flatten(1)
    shape = (-1,) + (1,) * (depth.ndim - 1)
    near = per_image.min(dim=1).values.view(shape)
    far = per_image.max(dim=1).values.view(shape)
    # an image with no depth range maps to 0, not to 1
    height = (far - depth) / (far - near).clamp_min(eps)
    return height.expand(-1, 3, *depth.shape[2:])


def marigold_postprocess(frames: torch.Tensor, prediction: str) -> torch.Tensor:
    if prediction == "none":
        return frames
    if prediction == "albedo":
        return _linear_to_srgb(frames)
    if prediction == "normals":
        return _encode_normals(frames)
    if prediction == "depth":
        return _depth_to_height(frames)
    raise ValueError(
        f"Unsupported marigold prediction {prediction!r}; "
        f"supported: {MARIGOLD_PREDICTIONS}"
    )


def format_map_pixels(
    frames: torch.Tensor, *, channels: str, bit_depth: int
) -> torch.Tensor:
    """Apply the channel layout and bit depth the map is saved with."""
    if channels == "grayscale" and frames.shape[1] in (3, 4):
        r, g, b = frames[:, 0:1], frames[:, 1:2], frames[:, 2:3]
        frames = _LUMA_WEIGHTS[0] * r + _LUMA_WEIGHTS[1] * g + _LUMA_WEIGHTS[2] * b
    if bit_depth == 16:
        # Integer frames reach the encoder unchanged; float ones are saved 8-bit.
        return torch.round(frames.clamp(0.0, 1.0) * 65535.0).to(torch.uint16)
    return frames
