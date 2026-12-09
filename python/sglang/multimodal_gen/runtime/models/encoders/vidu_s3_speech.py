# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (wav2vec/encoder.py).
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_SAMPLE_RATE = 16000
_TOKEN_RATE = 50


def sinc_resample(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Windowed-sinc resampler, torch-only (no torchaudio)."""
    if orig_freq == new_freq:
        return waveform

    orig_freq = int(orig_freq)
    new_freq = int(new_freq)
    gcd = math.gcd(orig_freq, new_freq)
    orig_freq //= gcd
    new_freq //= gcd

    in_shape = waveform.shape
    length = in_shape[-1]
    work = waveform.reshape(-1, 1, length).float()
    device = work.device

    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)

    idx = torch.arange(-width, width + orig_freq, device=device, dtype=torch.float32)
    t = (
        torch.arange(0, -new_freq, -1, device=device, dtype=torch.float32)[
            :, None, None
        ]
        / new_freq
        + idx[None, None, :] / orig_freq
    )
    t = t * base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0, device=device), torch.sin(t) / t)
    kernels = kernels * window * scale

    work = F.pad(work, (width, width + orig_freq))
    resampled = F.conv1d(work, kernels, stride=orig_freq)
    resampled = resampled.transpose(1, 2).reshape(work.shape[0], -1)

    target_length = math.ceil(new_freq * length / orig_freq)
    resampled = resampled[..., :target_length]
    out = resampled.reshape(*in_shape[:-1], resampled.shape[-1])
    return out.to(waveform.dtype)


def _feature_output_len(num_samples: int, conv_kernel, conv_stride) -> int:
    length = num_samples
    for kernel, stride in zip(conv_kernel, conv_stride):
        length = (length - kernel) // stride + 1
    return max(length, 0)


def _pad_audio_to_feature_len(
    audio: torch.Tensor, target_len: int, conv_kernel, conv_stride
) -> torch.Tensor:
    """Pad just enough samples for the conv stack to emit ``target_len`` frames."""
    cur_len = _feature_output_len(audio.shape[-1], conv_kernel, conv_stride)
    if cur_len >= target_len:
        return audio
    lo = audio.shape[-1]
    stride0 = conv_stride[0]
    hi = lo + (target_len - cur_len) * stride0
    while _feature_output_len(hi, conv_kernel, conv_stride) < target_len:
        hi += stride0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _feature_output_len(mid, conv_kernel, conv_stride) >= target_len:
            hi = mid
        else:
            lo = mid
    return F.pad(audio, (0, hi - audio.shape[-1]))


class Wav2Vec2Encoder(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    """wav2vec2 speech encoder for avatar audio conditioning.

    Input audio is ``[T]``, ``[C, T]`` or ``[B, C, T]`` at ``sample_rate``
    (48 kHz by default); channels are averaged to mono and the waveform is
    resampled to 16 kHz. Returns ``last_hidden_state`` ``[B, T_audio, 768]``
    at 50 tokens/s, aligned to the audio VAE latent grid.
    """

    layer_names = ["model.encoder.layers", "model.feature_extractor.conv_layers"]
    layerwise_offload_dit_group_enabled = False

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cuda",
        dtype: str | torch.dtype = "bf16",
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        self.dtype = _DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(path)
        self.model = Wav2Vec2Model.from_pretrained(path, dtype=self.dtype)
        self.model.to(self.device)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, waveform: torch.Tensor, sample_rate: int = 48000) -> torch.Tensor:
        if waveform.ndim == 3:
            mono = waveform.detach().float().mean(dim=1)
        elif waveform.ndim == 2:
            mono = waveform.detach().float().mean(dim=0, keepdim=True)
        elif waveform.ndim == 1:
            mono = waveform.detach().float().unsqueeze(0)
        else:
            raise ValueError(f"unexpected waveform shape: {tuple(waveform.shape)}")
        if mono.shape[-1] == 0:
            raise ValueError("waveform is empty")

        target_len = max(1, round(mono.shape[-1] / float(sample_rate) * _TOKEN_RATE))
        conv_kernel = self.model.config.conv_kernel
        conv_stride = self.model.config.conv_stride

        audio = sinc_resample(mono, sample_rate, _SAMPLE_RATE)
        audio = _pad_audio_to_feature_len(audio, target_len, conv_kernel, conv_stride)
        input_values = self.feature_extractor(
            [row.cpu().numpy() for row in audio],
            sampling_rate=_SAMPLE_RATE,
            return_tensors="pt",
        ).input_values.to(self.model.feature_projection.projection.weight)
        hidden = self.model(input_values).last_hidden_state
        if hidden.shape[1] < target_len:
            raise ValueError(
                f"wav2vec produced {hidden.shape[1]} frames < target_len={target_len}"
            )
        return hidden[:, :target_len].contiguous()
