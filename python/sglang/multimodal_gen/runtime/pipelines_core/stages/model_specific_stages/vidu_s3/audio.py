# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 engine/pipeline.py.
from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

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
