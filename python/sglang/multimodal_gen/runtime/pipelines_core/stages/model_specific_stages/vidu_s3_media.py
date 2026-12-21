# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 request media: caption timelines, audio, video and image inputs, output marking and realtime audio chunks."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import (
    resolve_ffmpeg_exe,
)
from sglang.multimodal_gen.runtime.realtime.session import BaseRealtimeState
from sglang.multimodal_gen.runtime.utils.process import local_media_subprocess_env


@dataclass(frozen=True)
class PromptSegment:
    start: float
    end: float
    prompt: str


def parse_prompt_timeline(
    prompt: str | list | dict,
    duration: float | None = None,
) -> list[PromptSegment]:
    """Parse a prompt timeline JSON into chronological segments.

    Accepted shapes::

        [{"time_range": [0, 5], "Style": "...", ...}, ...]
        [{"start": 0, "end": 5, "prompt": "..."}, ...]
        [[0, 5, "..."], ...]
        {"start": 0, "end": 5, "prompt": "..."}
        "plain prompt"  ->  one segment covering ``duration``

    A dict with ``time_range`` is encoded as JSON without that key, matching
    the structured captions used by the benchmark.
    """
    data = _load(prompt)
    segments = _parse(data, duration)
    return _validate(segments, duration)


def _load(prompt: str | list | dict):
    if not isinstance(prompt, str):
        return prompt
    text = prompt.strip()
    if not text.startswith(("[", "{")):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("prompt is not valid timeline JSON") from exc


def _parse(data, duration: float | None) -> list[PromptSegment]:
    if isinstance(data, str):
        return [PromptSegment(0.0, duration or 1.0, data)]
    if isinstance(data, dict):
        if "time_range" not in data and not {"start", "end", "prompt"} <= data.keys():
            return [
                PromptSegment(
                    0.0, duration or 1.0, json.dumps(data, ensure_ascii=False)
                )
            ]
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("prompt timeline must be a non-empty JSON list")

    segments = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            item = dict(item)
            if {"start", "end", "prompt"} <= item.keys():
                start, end, text = item["start"], item["end"], item["prompt"]
            elif "time_range" in item:
                start, end = item.pop("time_range")
                text = (
                    item["prompt"]
                    if set(item) == {"prompt"}
                    else json.dumps(item, ensure_ascii=False)
                )
            else:
                raise ValueError(
                    f"prompt timeline item {index} needs start/end/prompt or time_range"
                )
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, text = item
        else:
            raise ValueError(f"prompt timeline item {index} has unsupported shape")
        segments.append(PromptSegment(float(start), float(end), str(text)))
    return segments


def _validate(
    segments: list[PromptSegment], duration: float | None
) -> list[PromptSegment]:
    previous_end = 0.0
    for index, segment in enumerate(segments):
        if not math.isfinite(segment.start) or not math.isfinite(segment.end):
            raise ValueError(f"prompt timeline item {index} has non-finite times")
        if segment.start < 0 or segment.end <= segment.start:
            raise ValueError(
                f"prompt timeline item {index} has invalid range "
                f"[{segment.start}, {segment.end}]"
            )
        if segment.start < previous_end - 1e-6:
            raise ValueError(
                f"prompt timeline item {index} overlaps the previous segment"
            )
        if segment.start > previous_end + 1e-6:
            # Avatar samples the head at zero and the body every half-second.
            # An interval ending at a sample excludes it; the next start includes it.
            if duration is None or (
                previous_end < duration
                and math.ceil(previous_end * 2) / 2 < min(segment.start, duration)
            ):
                raise ValueError(
                    "Vidu S3 prompt timeline must cover sampled times without gaps"
                )
        elif segment.start != previous_end:
            # The backbone selects captions using exact half-open intervals.
            if segment.end <= previous_end:
                raise ValueError(
                    f"prompt timeline item {index} ends within the previous segment"
                )
            segments[index] = PromptSegment(previous_end, segment.end, segment.prompt)
        previous_end = segment.end

    if duration is not None:
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration must be positive")
        if segments[-1].end < duration:
            tail = segments[-1]
            segments[-1] = PromptSegment(tail.start, duration, tail.prompt)
        segments = [
            PromptSegment(s.start, min(s.end, duration), s.prompt)
            for s in segments
            if s.start < duration
        ]
        if not segments:
            raise ValueError(f"prompt timeline has no segment within {duration}s")
    return segments


_HEAD_SECONDS = 1 / 6
_AUDIO_SAMPLE_RATE = 48000
_CHUNK_SAMPLES = 24000
_CHUNK_TOKENS = 25
_AUDIO_LATENT_CHANNELS = 64


def require_avatar_audio_samples(frames: int, rate: int, samples: int) -> int:
    """Validate duration on the same rounded 48 kHz grid as interpolation."""
    available = round(frames * _AUDIO_SAMPLE_RATE / rate)
    if available < samples:
        raise ValueError("Driving audio is shorter than requested Avatar video")
    return available


def _read_avatar_waveform(path, samples: int) -> torch.Tensor:
    """Read the requested 48 kHz prefix on the original interpolation grid."""
    scale_factor = None
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        total = len(source)
        output_frames = require_avatar_audio_samples(total, rate, samples)
        frames = samples if rate == _AUDIO_SAMPLE_RATE else total
        if rate != _AUDIO_SAMPLE_RATE and samples < output_frames:
            # size-based linear interpolation uses float32(input) / float32(output)
            # for its coordinates. Preserve that step when resampling a prefix.
            step = float(np.float32(total) / np.float32(output_frames))
            factor = 1.0 / step
            prefix = math.ceil((samples + 1) * step) + 1
            # Include the right-hand neighbor. Keep the full grid for very large
            # indices or when a prefix would trigger PyTorch's same-size copy.
            if (
                max(samples, prefix) < 2**23
                and prefix < total
                and math.floor(prefix * factor) != prefix
            ):
                frames = prefix
                scale_factor = factor
        audio = source.read(frames=frames, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio[:, :2].T.copy())[None]
    if rate != _AUDIO_SAMPLE_RATE:
        if len(audio) < frames:
            scale_factor = None
            output_frames = require_avatar_audio_samples(len(audio), rate, samples)
        wave = F.interpolate(
            wave,
            size=output_frames if scale_factor is None else None,
            scale_factor=scale_factor,
            mode="linear",
            align_corners=False,
        )
    if wave.shape[-1] < samples:
        raise ValueError("Driving audio is shorter than requested Avatar video")
    return wave.expand(-1, 2, -1)[..., :samples]


def _fit_audio(audio: torch.Tensor, duration: float) -> torch.Tensor:
    """Trim/pad source audio to whole 0.5 s chunks covering ``duration``."""
    if audio.ndim != 3 or audio.shape[0] != 1:
        raise ValueError(f"audio must be [1, C, T], got {tuple(audio.shape)}")
    if audio.shape[1] == 1:
        audio = audio.repeat(1, 2, 1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    target = max(1, int(duration * _AUDIO_SAMPLE_RATE))
    target = -(-target // _CHUNK_SAMPLES) * _CHUNK_SAMPLES
    audio = audio.clamp(-1, 1)[..., :target]
    return F.pad(audio, (0, max(0, target - audio.shape[-1])))


def _encode_audio_chunks(
    audio_vae,
    waveform: torch.Tensor,
    token_boundaries: Sequence[int],
    *,
    overlap_tokens: int = 0,
) -> torch.Tensor:
    """Encode token intervals independently, cropping any added overlap context."""
    stride = audio_vae.downsampling_ratio
    pieces = []
    for start, stop in itertools.pairwise(token_boundaries):
        left = max(0, (start - overlap_tokens) * stride)
        right = min(waveform.shape[-1], (stop + overlap_tokens) * stride)
        latent = audio_vae.encode(waveform[..., left:right])
        drop = start - left // stride
        pieces.append(latent[..., drop : drop + stop - start])
    return torch.cat(pieces, dim=2)


def _build_avatar_audio(
    audio: torch.Tensor,
    duration: float,
    audio_vae,
    wav2vec,
    device: torch.device,
    max_workers: int = 1,
) -> torch.Tensor:
    """Build ``[1, 832, 8 + 50 * duration]`` avatar audio conditioning (fp32).

    The head, each audio chunk and wav2vec are independent encoders. Up to
    ``max_workers`` of them run at once. Each keeps its op shapes and the
    intra-op thread count, so the result has the same bits as a serial run.
    """
    if abs(duration * 2 - round(duration * 2)) > 1e-6:
        raise ValueError("avatar audio requires duration in 0.5 s steps")
    if (audio_vae.sample_rate, audio_vae.downsampling_ratio) != (48000, 960):
        raise ValueError("avatar audio requires the 48 kHz / 960 DAC grid")
    body = _fit_audio(audio, duration)
    head = body.new_zeros(1, body.shape[1], round(_AUDIO_SAMPLE_RATE * _HEAD_SECONDS))
    boundaries = range(
        0, body.shape[-1] // audio_vae.downsampling_ratio + 1, _CHUNK_TOKENS
    )
    chunks = list(itertools.pairwise(boundaries))
    with ThreadPoolExecutor(max(1, min(max_workers, len(chunks) + 2))) as pool:
        # Longest first: wav2vec, then the chunks, then the short head.
        speech = pool.submit(wav2vec, torch.cat([head, body], dim=-1))
        pieces = [
            pool.submit(
                _encode_audio_chunks, audio_vae, body, interval, overlap_tokens=5
            )
            for interval in chunks
        ]
        pieces.insert(0, pool.submit(audio_vae.encode, head))
        latents = torch.cat([piece.result() for piece in pieces], dim=2)
        speech = speech.result().transpose(1, 2)
    if latents.shape[-1] != speech.shape[-1]:
        raise ValueError(
            f"audio condition length mismatch: {latents.shape[-1]} != {speech.shape[-1]}"
        )
    return torch.cat([latents.to(device), speech.to(device)], dim=1)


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


def _editing_source_metadata(path, frame_limit):
    # framecrc reports oriented dimensions and one record per sampled frame.
    # wrapped_avframe avoids encoding or transferring the pixels during admission.
    metadata = _read_video(
        path,
        "fps=24:round=up",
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


def probe_source(path, *, avatar, frame_limit, requested=None, source_size=None):
    """Return the refiner canvas and the number of video frames probed.

    ``source_size``, when a list, receives the oriented source width and height
    so the media stage can decode without probing the file again.
    """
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
    if source_size is not None:
        source_size[:] = [width, height]
    if requested is not None:
        return requested, frames
    low_width, low_height = (_size if avatar else _editing_size)(width, height)
    return (2 * low_width, 2 * low_height), frames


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


def _avatar_reference_image(path, side=512):
    """Load an Avatar reference at the 512x512-area grid, rounded to 16."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        scale = math.sqrt(side * side / (image.width * image.height))
        width = max(1, round(image.width * scale / 16)) * 16
        height = max(1, round(image.height * scale / 16)) * 16
        if width * height > 2 * side * side:
            raise ValueError(
                f"Avatar reference aspect ratio cannot fit the backbone grid: {path}"
            )
        rgb = np.asarray(
            image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
        )
    return torch.from_numpy(rgb / 127.5 - 1).permute(2, 0, 1)[None, :, None]


def parse_avatar_reference_timeline(
    timeline: str | list, duration: float
) -> list[tuple[float, tuple[str, ...]]]:
    """Parse ``[{"start": s, "images": [...]}, ...]`` into reference changes.

    Paths in a JSON file are relative to that file; inline paths to the caller.
    Changes that start at or after ``duration`` are dropped.
    """
    base = Path.cwd()
    if isinstance(timeline, str):
        if timeline.lstrip().startswith("["):
            timeline = json.loads(timeline)
        else:
            path = Path(timeline)
            base = path.parent
            timeline = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(timeline, list):
        raise ValueError("Avatar reference timeline must be a JSON array")
    changes, previous = [], -1.0
    for item in timeline:
        if not isinstance(item, dict) or item.keys() != {"start", "images"}:
            raise ValueError("Avatar reference timeline entries need start and images")
        start, images = item["start"], item["images"]
        if (
            type(start) not in (int, float)
            or not math.isfinite(start)
            or start < 0
            or start <= previous
        ):
            raise ValueError(
                "Avatar reference start times must be finite, nonnegative and increasing"
            )
        if (
            not isinstance(images, list)
            or len(images) > 3
            or not all(isinstance(i, str) and i.strip() for i in images)
        ):
            raise ValueError("Each Avatar reference set takes up to three image paths")
        previous = start
        if start < duration:
            changes.append(
                (float(start), tuple(str((base / i).resolve()) for i in images))
            )
    return changes


def _padded_frames(frames):
    # The VAE consumes at least nine frames and then groups of four.
    padded = max(9, frames)
    return padded + (1 - padded) % 4


@dataclass(frozen=True, slots=True)
class _EditingRGB:
    """One immutable decoded block. Derive the key and the pixels from the same bytes."""

    data: bytes = field(repr=False)
    source_size: tuple[int, int]
    size: tuple[int, int]
    frames: int
    device: torch.device

    @property
    def shape(self):
        width, height = self.size
        return (1, 3, _padded_frames(self.frames), height, width)

    def cache_key(self):
        # The resize and padding rules fix the FP32 tensor layout.
        return (
            "vidu-editing-rgb24-v1",
            hashlib.sha256(self.data).digest(),
            self.source_size,
            self.size,
            self.frames,
            self.device,
        )

    def resize(self):
        return _resize_video(
            (self.data,), self.size, self.frames, self.source_size, self.device
        )[0]


def _video(path, size, limit, source_size=None, device=None, *, defer_resize=False):
    """Sample at 24 fps, then resize full-resolution frames in float.

    Each output timestamp takes the source frame at or before it, and frames
    are resized with antialiased bilinear interpolation, as in the reference.
    ``device`` moves the RGB bytes there and resizes on it; a GPU resize
    rounds differently from the CPU one (about 4e-5 at most), so callers pass
    it only above quality="exact".
    """
    width, height = size
    if source_size is None:
        source_width, source_height, _ = _editing_source_metadata(path, limit)
    else:
        source_width, source_height = source_size
    frame_bytes = source_width * source_height * 3
    # Read about 4 MiB at a time in whole groups of eight frames, and resize
    # each group of eight as FFmpeg delivers it.
    block_frames = 8 * max(1, (4 << 20) // (8 * frame_bytes))
    block_bytes = block_frames * frame_bytes
    blocks = _read_video(
        path,
        "fps=24:round=up",
        limit,
        ["-f", "rawvideo", "-pix_fmt", "rgb24"],
        block_bytes=block_bytes,
    )
    source_size = (source_width, source_height)
    # Preserve streaming for large clips. A short final read fits the decoder's
    # existing buffer. Consume EOF (including FFmpeg exit status) before lookup.
    if (
        defer_resize
        and device is not None
        and device.type == "cuda"
        and width > source_width
        and height > source_height
        and block_bytes <= 4 << 20
    ):
        first = next(blocks, b"")
        if len(first) < block_bytes:
            second = next(blocks, None)
            if second is None:
                frames, tail = divmod(len(first), frame_bytes)
                if tail:
                    raise ValueError("Incomplete RGB frame from Editing source")
                _check_frames(frames, limit)
                return _EditingRGB(
                    first, source_size, tuple(size), frames, device
                ), frames
            blocks = itertools.chain((second,), blocks)
        blocks = itertools.chain((first,), blocks)
    return _resize_video(blocks, size, limit, source_size, device)


def _resize_video(blocks, size, limit, source_size, device):
    width, height = size
    source_width, source_height = source_size
    frame_bytes = source_width * source_height * 3
    chunks = []
    for data in blocks:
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

    pixels = torch.empty(
        (1, 3, _padded_frames(frames), height, width),
        dtype=torch.float32,
        device=device,
    )
    start = 0
    for chunk in chunks:
        pixels[0, :, start : start + len(chunk)] = chunk.transpose(0, 1)
        start += len(chunk)
    del chunks
    pixels[:, :, frames:] = pixels[:, :, frames - 1 : frames]
    return pixels, frames


@lru_cache(maxsize=16)
def _mark_alpha(width: int, device: torch.device) -> torch.Tensor:
    # Rendered once per width and device: the per-window host-to-device copy
    # from pageable memory waited for all queued GPU work.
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
    return (
        torch.from_numpy(np.array(mask))
        .to(device=device, dtype=torch.float32)
        .div_(255)
    )


def marked_video(frames: torch.Tensor) -> torch.Tensor:
    """Apply the Vidu output mark after the last frame has been used for feedback."""
    width, height = frames.size(-1), frames.size(-2)
    alpha = _mark_alpha(width, frames.device)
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


# The live engine receives 0.5 s of 24 kHz mono PCM per chunk.
VIDU_REALTIME_PCM_CONDITION = "vidu_s3_pcm"
VIDU_REALTIME_INPUT_RATE = 24000
VIDU_REALTIME_CHUNK_BYTES = VIDU_REALTIME_INPUT_RATE  # 12000 int16 samples
VIDU_REALTIME_AUDIO_RATE = 48000
VIDU_REALTIME_CHUNK_FRAMES = 12

_HEAD_SAMPLES = VIDU_REALTIME_AUDIO_RATE // 6
_HEAD_TOKENS = 8
_BODY_TOKENS = 25
_DAC_CONTEXT_TOKENS = 5


def pcm_waveform(pcm: bytes) -> torch.Tensor:
    """24 kHz mono little-endian int16 -> [1, 2, samples] at 48 kHz."""
    from sglang.multimodal_gen.runtime.models.encoders.vidu_s3_speech import (
        sinc_resample,
    )

    if len(pcm) != VIDU_REALTIME_CHUNK_BYTES:
        raise ValueError(
            f"Vidu S3 realtime audio chunks must be {VIDU_REALTIME_CHUNK_BYTES} bytes"
        )
    mono = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32))
    mono = mono / 32768.0
    wave = sinc_resample(mono, VIDU_REALTIME_INPUT_RATE, VIDU_REALTIME_AUDIO_RATE)
    return wave.expand(1, 2, -1).contiguous()


def audio_condition(
    dac, speech, wave: torch.Tensor, previous: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """DAC and Wav2Vec tokens for one live chunk, as in the reference engine.

    The first call encodes the silent head (8 tokens). Later chunks give the
    DAC five tokens of left context and Wav2Vec the previous chunk, then keep
    the 25 tokens of the current chunk.
    """
    if previous is None:
        tokens = _HEAD_TOKENS
        dac_wave = speech_wave = wave
    else:
        tokens = _BODY_TOKENS
        context = _DAC_CONTEXT_TOKENS * dac.downsampling_ratio
        dac_wave = torch.cat((previous[..., -context:], wave), dim=-1)
        speech_wave = torch.cat((previous, wave), dim=-1)
    audio_ref = dac.encode(dac_wave)[..., -tokens:]
    speech_cond = speech(speech_wave).transpose(1, 2)[..., -tokens:]
    if audio_ref.shape[-1] != tokens or speech_cond.shape[-1] != tokens:
        raise RuntimeError(f"Avatar audio encoders must both produce {tokens} tokens")
    return audio_ref.float().cpu().contiguous(), speech_cond.float().cpu().contiguous()


def silent_head() -> torch.Tensor:
    return torch.zeros(1, 2, _HEAD_SAMPLES)


class ViduS3RealtimeState(BaseRealtimeState):
    """State kept between the chunks of a realtime Avatar session.

    Main-rank stages broadcast the request, session included, so the state holds
    only CPU tensors and plain values; every rank receives rank 0's copy. The
    backbone, refiner and causal VAE reset themselves when a session starts.
    """

    def __init__(self) -> None:
        self.caption: str | None = None
        self.prompt_embeds = None
        self.prompt_mask = None
        self.previous_wave: torch.Tensor | None = None
        self.height: int | None = None
        self.width: int | None = None
        self.reference_latent: torch.Tensor | None = None
        self.latent_start = 0

    def dispose(self) -> None:
        self.prompt_embeds = self.prompt_mask = None
        self.previous_wave = self.reference_latent = None
