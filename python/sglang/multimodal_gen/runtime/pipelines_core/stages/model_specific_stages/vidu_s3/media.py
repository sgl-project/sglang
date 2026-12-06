# SPDX-License-Identifier: Apache-2.0
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import (
    resolve_ffmpeg_exe,
)
from sglang.multimodal_gen.runtime.utils.process import local_media_subprocess_env


def _size(width, height, side=512):
    ratio = width / height
    return max(16, round(side * math.sqrt(ratio) / 16) * 16), max(
        16, round(side / math.sqrt(ratio) / 16) * 16
    )


def _read_video(path, filters, limit, output):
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
    return subprocess.check_output(
        [*args, *output, "pipe:1"], env=local_media_subprocess_env()
    )


def _check_frames(count, limit):
    if limit is not None and count != limit:
        raise ValueError(
            f"Editing source has {count} frames at 24 fps, expected {limit}"
        )
    if count == 0:
        raise ValueError("Editing source contains no frames at 24 fps")


def _editing_source_metadata(path, frame_limit):
    # framecrc reports oriented dimensions and one record per sampled frame.
    # wrapped_avframe avoids encoding or transferring the pixels during admission.
    records = (
        _read_video(
            path,
            "fps=24",
            frame_limit,
            ["-c:v", "wrapped_avframe", "-f", "framecrc"],
        )
        .decode("ascii")
        .splitlines()
    )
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


def probe_source(path, *, avatar, frame_limit, requested=None):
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
            width, height, frames = _editing_source_metadata(path, frame_limit)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"Cannot read Editing source video: {path}") from exc
    if requested is not None:
        return requested, frames
    low_width, low_height = _size(width, height)
    return (2 * low_width, 2 * low_height), frames


def _image(path, size=None):
    with Image.open(path) as source:
        size = size or _size(*source.size)
        rgb = np.asarray(
            source.convert("RGB").resize(size, Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


def _video(path, size, limit):
    width, height = size
    raw = _read_video(
        path,
        f"fps=24,scale={width}:{height}:flags=bicubic",
        limit,
        ["-f", "rawvideo", "-pix_fmt", "rgb24"],
    )
    frames = len(raw) // (width * height * 3)
    _check_frames(frames, limit)
    rgb = np.frombuffer(raw, np.uint8).reshape(frames, height, width, 3)

    # The VAE consumes at least nine frames and then groups of four.
    padded = max(9, frames)
    padded += (1 - padded) % 4
    if padded == frames:
        pixels = rgb.copy().transpose(3, 0, 1, 2)
    else:
        pixels = np.empty((3, padded, height, width), dtype=np.uint8)
        pixels[:, :frames] = rgb.transpose(3, 0, 1, 2)
        pixels[:, frames:] = pixels[:, frames - 1 : frames]
    # Release the decoded bytes before expanding the padded clip to float32.
    del raw, rgb
    return torch.from_numpy(pixels)[None].float().div_(127.5).sub_(1), frames
