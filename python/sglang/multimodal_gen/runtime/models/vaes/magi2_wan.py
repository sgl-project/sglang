# SPDX-License-Identifier: Apache-2.0
"""Wan2.2 encoding of MAGI-2 first frames and reference media."""

from __future__ import annotations

import numpy as np
import torch

from sglang.multimodal_gen.configs.models.vaes.base import (
    get_channelwise_decode_scale_and_shift,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    AutoencoderKLWan,
    feat_idx,
    forward_context,
    patchify,
)


def _frames_chunk_to_pixels(
    chunk: np.ndarray | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    is_hwc_uint8: bool,
) -> torch.Tensor:
    """Move one causal temporal chunk onto ``device`` in ``[B, 3, t, H, W]`` format."""
    if isinstance(chunk, np.ndarray):
        if not chunk.flags["C_CONTIGUOUS"]:
            chunk = np.ascontiguousarray(chunk)
        chunk = torch.from_numpy(chunk)
        is_hwc_uint8 = True
    if is_hwc_uint8:
        # Transfer raw uint8 bytes (4x smaller PCIe payload than FP32) and normalize on device.
        pixels = (
            chunk.to(device=device, non_blocking=False)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .float()
            .div_(127.5)
            .sub_(1.0)
        )
        return pixels if dtype == torch.float32 else pixels.to(dtype=dtype)
    return chunk.to(device=device, dtype=dtype, non_blocking=False)


class Magi2WanEncoder(AutoencoderKLWan):
    @torch.no_grad()
    def _encode_chunks_streaming(
        self,
        source: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Stream causal temporal chunks (frame 0, then 4-frame windows) through the encoder.

        Avoids materializing the full ``[1, 3, T, H, W]`` FP32 pixel buffer or a
        full-video ``patchify`` copy on GPU, saving >4 GiB peak VRAM on 30 s
        896x512 reference videos while matching ``encode_video`` numerically.
        """
        weight = self.quant_conv.weight
        target_device = weight.device
        target_dtype = weight.dtype
        is_numpy = isinstance(source, np.ndarray)
        is_hwc_uint8 = is_numpy or (
            torch.is_tensor(source) and source.ndim == 4 and source.dtype == torch.uint8
        )
        total_frames = source.shape[0] if is_hwc_uint8 else source.shape[2]
        if total_frames < 1:
            raise ValueError("Magi2WanEncoder received an empty frame sequence")

        patch_size = self.config.patch_size
        iter_ = 1 + (total_frames - 1) // 4
        latent_chunks: list[torch.Tensor] = []

        with self._fresh_feature_cache():
            with forward_context(
                feat_cache_arg=self._enc_feat_map, feat_idx_arg=self._enc_conv_idx
            ):
                for i in range(iter_):
                    feat_idx.set(0)
                    start = 0 if i == 0 else 1 + 4 * (i - 1)
                    end = 1 if i == 0 else 1 + 4 * i
                    raw_slice = (
                        source[start:end] if is_hwc_uint8 else source[:, :, start:end]
                    )
                    chunk = _frames_chunk_to_pixels(
                        raw_slice,
                        target_device,
                        target_dtype,
                        is_hwc_uint8=is_hwc_uint8,
                    )
                    if patch_size is not None:
                        chunk = patchify(chunk, patch_size=patch_size)
                    latent_chunks.append(self.encoder(chunk))
                    del chunk
            out = (
                latent_chunks[0]
                if len(latent_chunks) == 1
                else torch.cat(latent_chunks, dim=2)
            )
            del latent_chunks
            enc = self.quant_conv(out)
            del out
        return enc[:, : self.z_dim]

    def _normalize_mu(self, mu: torch.Tensor) -> torch.Tensor:
        scale, shift = get_channelwise_decode_scale_and_shift(
            self.config.arch_config, mu.device, torch.float32
        )
        return (mu - shift) * scale

    @torch.no_grad()
    def encode_video_streaming(
        self,
        frames: np.ndarray | torch.Tensor,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Stream ``[T, H, W, 3]`` uint8 frames or ``[1, 3, T, H, W]`` pixels -> normalized FP32 means."""
        mu = self._encode_chunks_streaming(frames)
        result = self._normalize_mu(mu)
        del mu
        if device is not None:
            result = result.to(device)
        return result

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """[1, 3, T, H, W] in [-1, 1] -> normalized posterior means, in FP32."""
        return self.encode_video_streaming(pixels)


EntryClass = Magi2WanEncoder
