"""Kimi-K2.5/K3 device image preprocessing where ``mm.resize_rgb`` does not run.

``mm.resize_rgb`` has no ROCm build, so there the processors keep the float32
path they ran before it: antialiased bicubic ``F.interpolate`` rounded to 8-bit
levels, a float transparent-background fill, then float32 scale and bias. It is
close to the checkpoint processors, not bit-exact. K3 images are staged as the
exact path stages them, and RGBA is resized premultiplied by alpha, as Pillow
does. Remove this module once ``mm.resize_rgb`` runs on ROCm and is verified
bit-exact there.
"""

import functools
from collections import defaultdict
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.srt.multimodal.kimi_k3_image_processing import to_chw_uint8

_RESIZE_SOURCE_BATCH_BYTES = 2 * 1024**3


def chw_rgb(image: Union[torch.Tensor, Image.Image], device) -> torch.Tensor:
    """K2.5 staging: (3, H, W) uint8 RGB on ``device``."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"))
        return torch.from_numpy(arr).permute(2, 0, 1).to(device)
    if image.dtype != torch.uint8:
        raise ValueError(
            f"Kimi GPU preprocessing expects raw uint8 pixels, got {image.dtype}"
        )
    image = image.to(device)
    if image.dim() == 2:
        image = image.unsqueeze(0)
    c = image.shape[0]
    if c == 3:
        return image
    if c == 1:
        return image.repeat(3, 1, 1)
    return image[:3]


def fill_transparent_bg(x: torch.Tensor, bg_config: Union[dict, None]) -> torch.Tensor:
    if x.shape[1] == 3:
        return x
    rgb = x[:, :3]
    if bg_config is None:
        return rgb

    _, _, height, width = x.shape
    pattern = bg_config.get("pattern", "black")
    if pattern == "chessboard":
        square = bg_config.get("chessboard_square_size", 16)
        white = float(bg_config.get("chessboard_white_value", 255))
        gray = float(bg_config.get("chessboard_gray_value", 200))
        top_left = bg_config.get("chessboard_square_on_top_left", True)
        ys = torch.arange(height, device=x.device) // square
        xs = torch.arange(width, device=x.device) // square
        parity = (ys.unsqueeze(1) + xs.unsqueeze(0)) % 2
        background = torch.where(parity == (1 if top_left else 0), gray, white)
        background = background.unsqueeze(0).expand(3, height, width)
    elif pattern == "white":
        background = torch.full((3, height, width), 255.0, device=x.device)
    elif pattern == "black":
        background = torch.zeros(3, height, width, device=x.device)
    elif pattern == "gray":
        background = torch.full((3, height, width), 128.0, device=x.device)
    else:
        raise ValueError(f"Invalid background pattern: {pattern}")

    alpha = (x[:, 3:4] / 255.0).clamp(0.0, 1.0)
    return (alpha * rgb + (1.0 - alpha) * background).clamp(0.0, 255.0).floor_()


@functools.lru_cache(maxsize=8)
def _normalization_tensors(
    image_mean: tuple[float, ...], image_std: tuple[float, ...], device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Cached, as the processors cached them before; a few bytes per config.
    scale = torch.tensor(
        [1.0 / (255.0 * std) for std in image_std],
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)
    bias = torch.tensor(
        [-mean / std for mean, std in zip(image_mean, image_std)],
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)
    return scale, bias


def _resize_bicubic_if_needed(
    image: torch.Tensor, target_height: int, target_width: int
) -> torch.Tensor:
    """Antialiased bicubic downscale, rounded and clipped to 8-bit levels as PIL returns.

    RGBA goes through Pillow's premultiplied round trip, so colors under
    transparent pixels do not bleed into visible ones. It runs in place, in the
    float32 buffer (a float32 input is used as that buffer), so it needs no
    more memory than the RGB resize.
    """
    image = image.float()
    if image.shape[-2:] == (target_height, target_width):
        return image
    rgba = image.shape[1] == 4
    if rgba:
        # Pillow's round(value * alpha / 255); the quotient is never a tie.
        rgb, alpha = image[:, :3], image[:, 3:]
        half = torch.full((), 127.5, device=image.device)
        torch.addcmul(half, rgb, alpha, out=rgb).div_(255, rounding_mode="floor")
    image = (
        F.interpolate(
            image,
            size=(target_height, target_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        .round_()
        .clamp_(0.0, 255.0)
    )
    if rgba:
        rgb, alpha = image[:, :3], image[:, 3:]
        # Pillow truncates 255 * value / alpha, and keeps the value where alpha
        # is 0; dividing by 255 there leaves the integer value unchanged.
        divisor = alpha.where(alpha > 0, 255.0)
        rgb.mul_(255).div_(divisor, rounding_mode="floor").clamp_(max=255.0)
    return image


def _normalize_and_patchify(
    image: torch.Tensor,
    image_scale: torch.Tensor,
    image_bias: torch.Tensor,
    patch_size: int,
    padded_height: int,
    padded_width: int,
) -> torch.Tensor:
    pad_height = padded_height - image.shape[-2]
    pad_width = padded_width - image.shape[-1]
    if pad_height > 0 or pad_width > 0:
        image = F.pad(image, (0, pad_width, 0, pad_height), value=0.0)
    image = torch.addcmul(image_bias, image, image_scale)
    batch, channels, height, width = image.shape
    grid_height = height // patch_size
    grid_width = width // patch_size
    image = image.view(batch, channels, grid_height, patch_size, grid_width, patch_size)
    return image.permute(0, 2, 4, 1, 3, 5).reshape(
        batch, -1, channels, patch_size, patch_size
    )


def _resize_images_by_source_shape(
    indexed_images: list[tuple[int, torch.Tensor]],
    target_height: int,
    target_width: int,
) -> list[torch.Tensor]:
    """Resize one target-size group, batching only images with the same source shape."""
    by_source_shape = defaultdict(list)
    for index, image in indexed_images:
        by_source_shape[(tuple(image.shape), image.dtype)].append((index, image))

    resized_by_index = {}
    for images in by_source_shape.values():
        if len(images) == 1:
            index, image = images[0]
            resized_by_index[index] = _resize_bicubic_if_needed(
                image.unsqueeze(0), target_height, target_width
            )
            continue

        sample = images[0][1]
        batch_size = len(images)
        # near-native resizes retain large outputs regardless of source chunking
        if sample.shape[-2] * sample.shape[-1] >= 4 * target_height * target_width:
            # source concat and its fp32 conversion coexist before downsampling
            source_bytes = sample.nbytes
            if sample.dtype != torch.float32:
                source_bytes += sample.numel() * 4
            batch_size = max(1, _RESIZE_SOURCE_BATCH_BYTES // max(1, source_bytes))
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            if len(chunk) == 1:
                source = chunk[0][1].unsqueeze(0)
            elif len(chunk) < len(images) and sample.dtype == torch.uint8:
                # cast into the resize input without staging an extra raw concat
                source = torch.empty(
                    (len(chunk), *sample.shape),
                    dtype=torch.float32,
                    device=sample.device,
                )
                torch.stack([image for _, image in chunk], out=source)
            else:
                source = torch.cat([image.unsqueeze(0) for _, image in chunk], dim=0)
            resized_batch = _resize_bicubic_if_needed(
                source, target_height, target_width
            )
            del source
            for local_index, (index, _) in enumerate(chunk):
                resized_by_index[index] = resized_batch[local_index : local_index + 1]

    return [resized_by_index[index] for index, _ in indexed_images]


def preprocess_images(
    images: list[Union[torch.Tensor, Image.Image]],
    resize_configs: list[dict],
    *,
    image_mean: Sequence[float],
    image_std: Sequence[float],
    patch_size: int,
    device: Optional[torch.device] = None,
    to_chw: Callable[..., torch.Tensor] = chw_rgb,
    post_resize: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize, pad, normalize and patchify, batching images of one target size.

    ``to_chw(image, device)`` stages each image; ``post_resize`` runs on each
    resized ``(B, C, H, W)`` batch (K3 fills transparent backgrounds there).
    Returns ``[patches, 3, patch_size, patch_size]`` float32 and ``[N, 3]`` grids.
    """
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    n = len(images)
    if n == 0:
        return (
            torch.empty(0, 3, patch_size, patch_size, device=device),
            torch.empty(0, 3, dtype=torch.int64),
        )
    image_scale, image_bias = _normalization_tensors(
        tuple(image_mean), tuple(image_std), device
    )

    groups = defaultdict(list)
    for idx, (image, config) in enumerate(zip(images, resize_configs)):
        target_h, target_w = config["new_height"], config["new_width"]
        padded_h = target_h + config["pad_height"]
        padded_w = target_w + config["pad_width"]
        groups[(target_h, target_w, padded_h, padded_w)].append((idx, image))

    all_patches = [None] * n
    all_grids = [None] * n
    for (target_h, target_w, padded_h, padded_w), group in groups.items():
        if len(group) == 1:
            idx, image = group[0]
            resized = [
                _resize_bicubic_if_needed(
                    to_chw(image, device).unsqueeze(0), target_h, target_w
                )
            ]
        else:
            indexed_images = [(idx, to_chw(image, device)) for idx, image in group]
            resized = _resize_images_by_source_shape(indexed_images, target_h, target_w)
        if post_resize is not None:
            # Per part: K3 turns RGBA into RGB here, and 3- and 4-channel
            # sources of one target size cannot be concatenated before it.
            resized = [post_resize(part) for part in resized]
        batch = _normalize_and_patchify(
            resized[0] if len(resized) == 1 else torch.cat(resized, dim=0),
            image_scale,
            image_bias,
            patch_size,
            padded_h,
            padded_w,
        )
        grid = (1, padded_h // patch_size, padded_w // patch_size)
        for i, (idx, _) in enumerate(group):
            all_patches[idx] = batch[i]
            all_grids[idx] = grid

    return torch.cat(all_patches, dim=0), torch.tensor(all_grids, dtype=torch.int64)


def preprocess_k3_images(
    images: list[Union[torch.Tensor, Image.Image]],
    resize_configs: list[dict],
    *,
    image_mean: Sequence[float],
    image_std: Sequence[float],
    patch_size: int,
    transparent_bg_config: Optional[dict],
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Staged as for the exact path: modes Pillow does not resample like RGB or
    # RGBA (palette, 1-bit, a transparency key, ...) are resized on the host
    # with the checkpoint's own call.
    staged = [
        to_chw_uint8(image, config) for image, config in zip(images, resize_configs)
    ]
    return preprocess_images(
        staged,
        resize_configs,
        image_mean=image_mean,
        image_std=image_std,
        patch_size=patch_size,
        device=device,
        to_chw=lambda image, device: image.to(device),
        post_resize=functools.partial(
            fill_transparent_bg, bg_config=transparent_bg_config
        ),
    )
