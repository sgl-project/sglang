# Copied and adapted from: https://github.com/huggingface/diffusers
# (modular_pipelines/kandinsky_s2v)

# SPDX-License-Identifier: Apache-2.0
"""Pure helpers of the Kandinsky S2V pipeline: buckets, chunk planning, speech
split, and the FramePack memory carried from one chunk to the next."""

from __future__ import annotations

import math

import numpy as np
import PIL.Image
import torch

from sglang.multimodal_gen.configs.models.dits.kandinsky_s2v import (
    KandinskyS2VArchConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_s2v import (
    KANDINSKY_S2V_AUDIO_SAMPLE_RATE,
    KANDINSKY_S2V_BUCKETS,
)
from sglang.multimodal_gen.runtime.models.dits.kandinsky_s2v import (
    audio_group_lengths,
)

AUDIO_TOKENS_PER_SECOND = 25
AUDIO_TOKEN_TOLERANCE = 0.95
TEMPORAL_COMPRESSION_RATIO = 4
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)
# RoPE scale of the 512 training buckets
ROPE_SCALE_FACTOR = (1.0, 2.0, 2.0)


def align(size: int, multiple: int) -> int:
    return (size // multiple) * multiple


def select_resolution(image: PIL.Image.Image) -> tuple[int, int]:
    """The ``(height, width)`` bucket closest in aspect ratio to the image."""
    aspect = image.width / image.height
    return min(KANDINSKY_S2V_BUCKETS, key=lambda res: abs(aspect - res[1] / res[0]))


def resize_and_crop(image: PIL.Image.Image, height: int, width: int) -> PIL.Image.Image:
    """Resize to cover the bucket and center-crop, with the rounding the model was trained with."""
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        resample=PIL.Image.Resampling.BILINEAR,
    )
    left = round((resized.width - width) / 2)
    top = round((resized.height - height) / 2)
    return resized.crop((left, top, left + width, top + height))


def chunk_seconds(num_latent_frames: int, fps: int) -> float:
    return ((num_latent_frames - 1) * TEMPORAL_COMPRESSION_RATIO + 1) / fps


def plan_num_chunks(track_seconds: float, num_latent_frames: int, fps: int) -> int:
    """How many chunks cover the speech track."""
    return max(
        1,
        math.ceil(
            track_seconds / chunk_seconds(num_latent_frames=num_latent_frames, fps=fps)
        ),
    )


def pad_waveform_with_silence(
    waveform: np.ndarray, target_duration: float
) -> np.ndarray:
    """Append silence so a 16 kHz waveform covers ``target_duration``."""
    original = waveform.shape[0] / KANDINSKY_S2V_AUDIO_SAMPLE_RATE
    if target_duration <= original + 0.01:
        return waveform
    pad_samples = int((target_duration - original) * KANDINSKY_S2V_AUDIO_SAMPLE_RATE)
    return np.concatenate([waveform, np.zeros(pad_samples, dtype=waveform.dtype)])


def trim_speech_to_frames(
    speech: torch.Tensor, num_frames: int, fps: int, sample_rate: int
) -> torch.Tensor:
    """The speech the rendered frames cover, so the MP4 audio ends with the video:
    an explicit ``num_chunks`` can render less than the whole track."""
    return speech[..., : round(num_frames * sample_rate / fps)]


def split_audio_embeds(audio_embeds: torch.Tensor, chunks: int) -> list[torch.Tensor]:
    """Split ``(S_audio, D)`` evenly over the chunks, dropping the ragged tail."""
    usable = (audio_embeds.shape[0] // chunks) * chunks
    if usable == 0:
        raise ValueError(
            f"{audio_embeds.shape[0]} audio tokens cannot be split into {chunks} chunks"
        )
    return list(audio_embeds[:usable].view(chunks, -1, audio_embeds.shape[1]).unbind(0))


def audio_rope_pos(
    num_audio_tokens: int, duration: int, device: torch.device
) -> torch.Tensor:
    """Audio token -> index of the latent frame it belongs to."""
    lengths = torch.tensor(
        audio_group_lengths(num_audio_tokens, duration), device=device
    )
    return (
        torch.arange(duration, device=device).repeat_interleave(lengths).to(torch.int32)
    )


def _memory_coefs(config: KandinskyS2VArchConfig):
    return (
        config.patch_proj1x_coef,
        config.patch_proj2x_coef,
        config.patch_proj4x_coef,
    )


def init_memory(
    config: KandinskyS2VArchConfig,
    height: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    """Zero FramePack memory for the first chunk, in ``[1x, 2x, 4x]`` order."""
    patch_size = config.patch_size
    buffers = []
    for bucket, coef in zip(config.frame_buckets, _memory_coefs(config), strict=True):
        h_mult, w_mult = patch_size[1] * coef[1], patch_size[2] * coef[2]
        buffers.append(
            torch.zeros(
                bucket,
                align(size=height, multiple=h_mult),
                align(size=width, multiple=w_mult),
                config.in_visual_dim,
                dtype=dtype,
                device=device,
            )
        )
    return buffers


def roll_memory(
    config: KandinskyS2VArchConfig, latents: torch.Tensor
) -> list[torch.Tensor]:
    """The tail of this chunk becomes the next chunk's memory, in ``[1x, 2x, 4x]`` order."""
    patch_size = config.patch_size
    frame_buckets = config.frame_buckets
    needed = sum(frame_buckets)
    if latents.shape[0] < needed:
        raise ValueError(
            f"latents have {latents.shape[0]} frames but the FramePack memory window "
            f"sum(frame_buckets)={needed} requires at least that many"
        )
    offsets = [0]
    for bucket in frame_buckets:
        offsets.append(offsets[-1] + bucket)

    height, width = latents.shape[1], latents.shape[2]
    buffers = []
    for i, coef in enumerate(_memory_coefs(config)):
        window = latents[
            latents.shape[0] - offsets[i + 1] : latents.shape[0] - offsets[i]
        ]
        h_mult, w_mult = patch_size[1] * coef[1], patch_size[2] * coef[2]
        buffers.append(
            window[
                :,
                : align(size=height, multiple=h_mult),
                : align(size=width, multiple=w_mult),
                :,
            ].clone()
        )
    return buffers


def memory_rope_pos(
    config: KandinskyS2VArchConfig, memory: list[torch.Tensor], device: torch.device
) -> list[list[torch.Tensor]]:
    """RoPE positions for ``[1x, 2x, 4x]`` memory, which sits at negative temporal indices."""
    patch_size = config.patch_size
    bounds = [0]
    for bucket in config.frame_buckets:
        bounds.append(bounds[-1] + bucket)

    out = []
    for i, (buffer, coef) in enumerate(zip(memory, _memory_coefs(config), strict=True)):
        height = buffer.shape[1] // patch_size[1]
        width = buffer.shape[2] // patch_size[2]
        out.append(
            [
                torch.arange(-bounds[i + 1], -bounds[i], coef[0], device=device),
                torch.arange(0, height, coef[1], device=device),
                torch.arange(0, width, coef[2], device=device),
            ]
        )
    return out
