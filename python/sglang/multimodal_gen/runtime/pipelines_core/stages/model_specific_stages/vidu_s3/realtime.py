# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (engine/runtime/backbone.py).
"""Per-session state and audio conditioning for realtime Vidu S3 Avatar."""

from __future__ import annotations

import numpy as np
import torch

from sglang.multimodal_gen.runtime.realtime.session import BaseRealtimeState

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
