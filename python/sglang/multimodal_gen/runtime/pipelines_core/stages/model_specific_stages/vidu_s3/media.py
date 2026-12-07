# SPDX-License-Identifier: Apache-2.0
import math
import subprocess
import sys
from collections import deque
from contextlib import suppress
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import (
    resolve_ffmpeg_exe,
)
from sglang.multimodal_gen.runtime.utils.process import local_media_subprocess_env


def _size(width, height, side=512):
    ratio = width / height
    return max(16, round(side * math.sqrt(ratio) / 16) * 16), max(
        16, round(side / math.sqrt(ratio) / 16) * 16
    )


def _editing_size(width, height, side=512):
    # Editing floors the 512x512-area preset to multiples of 16, unlike Avatar.
    scale = math.sqrt(side * side / (width * height))
    return max(1, int(width * scale / 16)) * 16, max(1, int(height * scale / 16)) * 16


def _read_video(path, filters, limit, output, *, block_bytes=64 * 1024):
    args = [
        resolve_ffmpeg_exe(),
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(Path(path).resolve(strict=True)),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        filters,
    ]
    if limit is not None:
        args.extend(["-frames:v", str(limit)])
    args.extend([*output, "pipe:1"])
    with subprocess.Popen(
        args, stdout=subprocess.PIPE, env=local_media_subprocess_env()
    ) as process:
        with process.stdout as stream:
            if sys.platform == "linux" and block_bytes >= 1024 * 1024:
                import fcntl

                # Some containers cap pipe capacity below 1 MiB.
                with suppress(OSError):
                    fcntl.fcntl(stream, fcntl.F_SETPIPE_SZ, 1024 * 1024)
            while block := stream.read(block_bytes):
                yield block
        if status := process.wait():
            raise subprocess.CalledProcessError(status, args)


def _check_frames(count, limit):
    if limit is not None and count != limit:
        raise ValueError(
            f"Editing source has {count} frames at 24 fps, expected {limit}"
        )
    if count == 0:
        raise ValueError("Editing source contains no frames at 24 fps")


def _editing_source_metadata(path, frame_limit, *, reference=False):
    # framecrc reports oriented dimensions and one record per sampled frame.
    # wrapped_avframe avoids encoding or transferring the pixels during admission.
    metadata = _read_video(
        path,
        "fps=24:round=up" if reference else "fps=24",
        frame_limit,
        ["-c:v", "wrapped_avframe", "-f", "framecrc"],
    )
    records = b"".join(metadata).decode("ascii").splitlines()
    frames = sum(line.startswith("0,") for line in records)
    _check_frames(frames, frame_limit)
    for line in records:
        if line.startswith("#dimensions "):
            width, height = line.partition(":")[2].strip().split("x")
            return int(width), int(height), frames
    raise ValueError("Could not determine Editing source dimensions")


def image_size(path, label):
    if not Path(path).is_file():
        raise ValueError(f"{label} requires a readable local image: {path}")
    try:
        with Image.open(path) as image:
            image.load()
            return image.size
    except OSError as exc:
        raise ValueError(f"{label} requires a readable local image: {path}") from exc


def probe_source(
    path, *, avatar, frame_limit, requested=None, source_size=None, reference=False
):
    """Return the refiner canvas and the number of video frames probed."""
    if isinstance(path, list):
        path = path[0]
    if avatar:
        width, height = image_size(path, "Avatar portrait")
        frames = None
    else:
        path = Path(path)
        if not path.is_file():
            raise ValueError(
                f"Editing source video requires a readable local file: {path}"
            )
        try:
            width, height, frames = _editing_source_metadata(
                path, frame_limit, reference=reference
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"Cannot read Editing source video: {path}") from exc
    if source_size is not None:
        source_size[:] = [width, height]
    if requested is not None:
        return requested, frames
    low_width, low_height = (_editing_size if reference and not avatar else _size)(
        width, height
    )
    return (2 * low_width, 2 * low_height), frames


def _image(path, size=None):
    with Image.open(path) as source:
        size = size or _size(*source.size)
        rgb = np.asarray(
            source.convert("RGB").resize(size, Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


def load_avatar_reference(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        side = 512
        scale = math.sqrt(side**2 / (image.width * image.height))
        width = max(1, round(image.width * scale / 16)) * 16
        height = max(1, round(image.height * scale / 16)) * 16
        if width * height > 2 * side**2:
            raise ValueError(
                f"Avatar reference aspect ratio cannot fit the backbone grid: {path}"
            )
        pixels = np.asarray(
            image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
        )
    return torch.from_numpy(pixels / 127.5 - 1.0).permute(2, 0, 1)[None, :, None]


def _video(path, size, limit):
    width, height = size
    frame_bytes = width * height * 3
    block_frames = max(1, (4 * 1024 * 1024) // frame_bytes)
    blocks = deque(
        _read_video(
            path,
            f"fps=24,scale={width}:{height}:flags=bicubic",
            limit,
            ["-f", "rawvideo", "-pix_fmt", "rgb24"],
            block_bytes=block_frames * frame_bytes,
        )
    )
    frames, partial_frame = divmod(sum(map(len, blocks)), frame_bytes)
    if partial_frame:
        raise ValueError("Incomplete RGB frame from Editing source")
    _check_frames(frames, limit)

    # The VAE consumes at least nine frames and then groups of four.
    padded = max(9, frames)
    padded += (1 - padded) % 4
    if padded == frames:
        pixels = np.empty((frames, height, width, 3), dtype=np.uint8).transpose(
            3, 0, 1, 2
        )
    else:
        pixels = np.empty((3, padded, height, width), dtype=np.uint8)
    # Release each FFmpeg block as its frames enter the final tensor. This
    # preserves the input strides without retaining a second full clip.
    start = 0
    while blocks:
        rgb = np.frombuffer(blocks.popleft(), np.uint8).reshape(-1, height, width, 3)
        stop = start + len(rgb)
        pixels[:, start:stop] = rgb.transpose(3, 0, 1, 2)
        start = stop
    if padded > frames:
        pixels[:, frames:] = pixels[:, frames - 1 : frames]
    # Keep the clip in RGB bytes across the media stage's rank broadcast.
    return torch.from_numpy(pixels)[None], frames


def _bicubic(image, size):
    rgb = np.asarray(image.resize(size, Image.Resampling.BICUBIC), dtype=np.float32)
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


def _portrait(path, size=None):
    """Return the Avatar portrait at ``size`` and at twice that size.

    Both come from one decode; a large PNG takes about 50 ms to decode.
    """
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    width, height = size or _size(*rgb.size)
    return _bicubic(rgb, (width, height)), _bicubic(rgb, (2 * width, 2 * height))


def _reference_image(path):
    """Load an Editing reference: EXIF orientation, white matte, bilinear resize."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode == "RGBA":
            matte = Image.new("RGB", image.size, "white")
            matte.paste(image, mask=image.getchannel("A"))
            image = matte
        rgb = np.asarray(
            image.convert("RGB").resize(
                _editing_size(*image.size), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


def _reference_video(path, size, limit, source_size=None, device=None):
    """Sample at 24 fps, then resize full-resolution frames in float.

    Each output timestamp takes the source frame at or before it, and frames
    are resized with antialiased bilinear interpolation, as in the reference.
    ``device`` moves the RGB bytes there and resizes on it; a GPU resize
    rounds differently from the CPU one (about 4e-5 at most), so callers pass
    it only above quality="exact".
    """
    width, height = size
    if source_size is None:
        source_width, source_height, _ = _editing_source_metadata(
            path, limit, reference=True
        )
    else:
        source_width, source_height = source_size
    frame_bytes = source_width * source_height * 3
    # Read about 4 MiB at a time in whole groups of eight frames, and resize
    # each group of eight as FFmpeg delivers it.
    block_frames = 8 * max(1, (4 << 20) // (8 * frame_bytes))
    chunks = []
    for data in _read_video(
        path,
        "fps=24:round=up",
        limit,
        ["-f", "rawvideo", "-pix_fmt", "rgb24"],
        block_bytes=block_frames * frame_bytes,
    ):
        if len(data) % frame_bytes:
            raise ValueError("Incomplete RGB frame from Editing source")
        rgb = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(
            -1, source_height, source_width, 3
        )
        if device is not None:
            rgb = rgb.to(device)
        for start in range(0, len(rgb), 8):
            chunk = torch.nn.functional.interpolate(
                rgb[start : start + 8].permute(0, 3, 1, 2).float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            chunks.append(chunk.div_(127.5).sub_(1))
    frames = sum(len(chunk) for chunk in chunks)
    _check_frames(frames, limit)

    # The VAE consumes at least nine frames and then groups of four.
    padded = max(9, frames)
    padded += (1 - padded) % 4
    pixels = torch.empty(
        (1, 3, padded, height, width), dtype=torch.float32, device=device
    )
    start = 0
    for chunk in chunks:
        pixels[0, :, start : start + len(chunk)] = chunk.transpose(0, 1)
        start += len(chunk)
    del chunks
    pixels[:, :, frames:] = pixels[:, :, frames - 1 : frames]
    return pixels, frames
