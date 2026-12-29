"""Color conversion and overlap blending for ImageSR pixel tiles."""

from collections.abc import Callable, Iterable, Iterator
from io import BytesIO
from math import ceil, pi
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageCms

from sglang.multimodal_gen.runtime.distributed import (
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.utils.vision import load_image


def _convert_icc_to_rgb(image: Image.Image) -> Image.Image:
    profile_data = image.info.get("icc_profile")
    if profile_data:
        try:
            source = ImageCms.getOpenProfile(BytesIO(profile_data))
            if (
                not ImageCms.getProfileDescription(source)
                .strip()
                .lower()
                .startswith("srgb")
            ):
                if image.mode in ("L", "LA"):
                    image = image.convert("L")
                elif image.mode not in ("RGB", "CMYK"):
                    image = image.convert("RGB")
                return ImageCms.profileToProfile(
                    image,
                    source,
                    ImageCms.createProfile("sRGB"),
                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                    outputMode="RGB",
                )
        except ImageCms.PyCMSError:
            pass
    return image.convert("RGB")


def load_rgb_pixels(source: str) -> torch.Tensor:
    """Load one oriented, color-managed RGB image as CPU FP32 BCHW pixels."""
    image = load_image(source, convert_method=_convert_icc_to_rgb)
    pixels = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)


def load_replica_rgb_pixels(source: str) -> torch.Tensor:
    """Read one input per request replica and share its pixels or its error."""
    if not model_parallel_is_initialized():
        return load_rgb_pixels(source)
    replica = get_replica_group()
    if replica.world_size == 1:
        return load_rgb_pixels(source)

    payload = None
    load_error = None
    if replica.rank_in_group == 0:
        try:
            pixels = load_rgb_pixels(source)
            payload = {"pixels": pixels.permute(0, 2, 3, 1).contiguous()}
        except Exception as exc:
            load_error = exc
            payload = {
                "error": f"Kandinsky ImageSR could not load its input image: {exc}"
            }

    payload = replica.broadcast_tensor_dict(payload)
    if "error" in payload:
        raise ValueError(payload["error"]) from load_error
    return payload["pixels"].permute(0, 3, 1, 2)


def _tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    return [*range(0, length - tile, stride), length - tile]


class ImageSRTile(NamedTuple):
    top: int
    left: int
    row: int
    col: int


class ImageSRTileGrid:
    """Replicate-pad LR borders and reconstruct HR pixels in row-major order."""

    def __init__(
        self,
        pixels: torch.Tensor,
        *,
        tile_size: int,
        upscale_factor: int,
        overlap: float,
    ) -> None:
        self.tile_size = tile_size
        self.upscale_factor = upscale_factor
        self.lq_tile_size = tile_size // upscale_factor
        self.height, self.width = pixels.shape[-2:]
        pad_h = max(0, self.lq_tile_size - self.height)
        pad_w = max(0, self.lq_tile_size - self.width)
        self.pixels = (
            F.pad(pixels, (0, pad_w, 0, pad_h), mode="replicate")
            if pad_h or pad_w
            else pixels
        )
        stride = max(1, int(self.lq_tile_size * (1.0 - overlap)))
        self.tops = _tile_positions(self.pixels.shape[-2], self.lq_tile_size, stride)
        self.lefts = _tile_positions(self.pixels.shape[-1], self.lq_tile_size, stride)

    def cells(self) -> Iterator[ImageSRTile]:
        for row, top in enumerate(self.tops):
            for col, left in enumerate(self.lefts):
                yield ImageSRTile(top, left, row, col)

    def prepare(self, cell: ImageSRTile) -> torch.Tensor:
        """Apply bicubic only within one LR tile and clip interpolation overshoot."""
        top, left = cell.top, cell.left
        tile = self.pixels[
            :, :, top : top + self.lq_tile_size, left : left + self.lq_tile_size
        ]
        if self.upscale_factor != 1:
            tile = F.interpolate(
                tile,
                size=(self.tile_size, self.tile_size),
                mode="bicubic",
                align_corners=False,
            )
        return tile.clamp(0.0, 1.0)

    def _window(self, hann: torch.Tensor, cell: ImageSRTile) -> torch.Tensor:
        wy, wx = hann.clone(), hann.clone()
        mid = self.tile_size // 2
        if cell.row == 0:
            wy[:mid] = 1.0
        if cell.row == len(self.tops) - 1:
            wy[mid:] = 1.0
        if cell.col == 0:
            wx[:mid] = 1.0
        if cell.col == len(self.lefts) - 1:
            wx[mid:] = 1.0
        return wy[:, None] * wx[None, :]

    def blend(
        self,
        predictions: Iterable[tuple[ImageSRTile, torch.Tensor]],
        device: torch.device,
    ) -> torch.Tensor:
        """Accumulate overlapped RGB in FP32 and crop to the exact output size."""
        factor, tile_size = self.upscale_factor, self.tile_size
        height, width = self.pixels.shape[-2:]
        output_hw = (height * factor, width * factor)
        accumulator = torch.zeros(
            (1, 3, *output_hw), dtype=torch.float32, device=device
        )
        weights = torch.zeros((1, 1, *output_hw), dtype=torch.float32, device=device)
        axis = torch.arange(tile_size, dtype=torch.float32, device=device)
        hann = 0.5 - 0.5 * torch.cos(2 * pi * axis / tile_size)
        for cell, prediction in predictions:
            top, left = cell.top * factor, cell.left * factor
            window = self._window(hann, cell)[None, None]
            accumulator[..., top : top + tile_size, left : left + tile_size] += (
                prediction * window
            )
            weights[..., top : top + tile_size, left : left + tile_size] += window
        result = accumulator / weights.clamp_min_(1e-6)
        return result[..., : self.height * factor, : self.width * factor]


def _vae_axis(length: int, side: int, overlap: float) -> tuple[list[int], int]:
    if length <= side:
        return [0], length
    count = 1 + ceil((length - side) / (side * (1 - overlap)))
    tile = min(side, 16 * ceil((length + (count - 1) * side * overlap) / (count * 16)))
    return [
        16 * round(i * (length - tile) / ((count - 1) * 16)) for i in range(count)
    ], tile


def flash_vae_pass(
    transform: Callable[[torch.Tensor], torch.Tensor],
    tensor: torch.Tensor,
    side: int,
    overlap: float,
    *,
    encode: bool,
) -> torch.Tensor:
    """Blend VAE tiles in latent space on encode and pixel space on decode."""
    src, dst = (1, 8) if encode else (8, 1)
    height, width = (n * src for n in tensor.shape[-2:])
    ys, th = _vae_axis(height, side, overlap)
    xs, tw = _vae_axis(width, side, overlap)
    if len(ys) == len(xs) == 1:
        return transform(tensor)
    acc = tensor.new_zeros(
        (1, 16 if encode else 3, height // dst, width // dst), dtype=torch.float32
    )
    weights = torch.zeros_like(acc[:, :1])

    def window(size: int, first: bool, last: bool) -> torch.Tensor:
        axis = torch.arange(size, device=tensor.device)
        values = 0.5 - 0.5 * torch.cos(2 * pi * axis / size)
        if first:
            values[: size // 2] = 1
        if last:
            values[size // 2 :] = 1
        return values

    for y in ys:
        wy = window(th // dst, y == 0, y + th == height)
        for x in xs:
            prediction = transform(
                tensor[..., y // src : (y + th) // src, x // src : (x + tw) // src]
            )
            wx = window(tw // dst, x == 0, x + tw == width)
            mask = wy[:, None] * wx[None, :]
            rows, cols = (
                slice(y // dst, (y + th) // dst),
                slice(x // dst, (x + tw) // dst),
            )
            acc[..., rows, cols].addcmul_(prediction.float(), mask)
            weights[..., rows, cols].add_(mask)
    return acc.div_(weights.clamp_min_(1e-8))


def flash_color_correction(
    decoded: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Restore the reference's low frequencies with a five-level binomial filter."""
    kernel = decoded.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    delta = reference - decoded
    for radius in (1, 2, 4, 8, 16):
        delta = F.conv2d(
            F.pad(delta, (radius,) * 4, mode="replicate"),
            kernel,
            dilation=radius,
            groups=3,
        )
    return (decoded + delta).clamp_(0, 1)
