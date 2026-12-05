# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def marked_video(frames: torch.Tensor) -> torch.Tensor:
    """Apply the Vidu output mark after the last frame has been used for feedback."""
    width, height = frames.size(-1), frames.size(-2)
    size = max(18, width // 32)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        font = ImageFont.load_default(size=size)
    text = "AI-generated"
    left, top, right, bottom = font.getbbox(text)
    mask = Image.new("L", (right - left + 1, bottom - top + 1))
    draw = ImageDraw.Draw(mask)
    draw.text((-left, -top), text, font=font, fill=255)
    alpha = (
        torch.from_numpy(np.array(mask))
        .to(device=frames.device, dtype=torch.float32)
        .div_(255)
    )
    pixels = frames.mul_(0.5).add_(0.5).clamp_(0, 1)
    h, w = alpha.shape
    h, w = min(h, height - 1), min(w, width - 1)
    alpha = alpha[:h, :w]
    y, x = max(0, height - h - 10), max(0, width - w - 10)
    region = pixels[..., y : y + h, x : x + w]
    shadow = pixels[..., y + 1 : y + h + 1, x + 1 : x + w + 1]
    shadow.mul_(1 - alpha * 0.10)
    region.lerp_(torch.ones_like(alpha), alpha * 0.15)
    return pixels
