# SPDX-License-Identifier: MIT
# MIT License
#
# Copyright (c) 2023 Ollin Boer Bohan
# Copyright (c) 2025 Ollin Boer Bohan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Tiny AutoEncoder decoders adapted from madebyollin/taesd and taehv.

Decoders take each checkpoint's diffusion-normalized latents and return
unit-range pixels: BCHW for images, BCTHW for video.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _taehv_pack_memblock_kernel(
        x_ptr,
        prev_ptr,
        packed_ptr,
        carry_out_ptr,
        T: int,
        CHW: int,
        HAS_PREV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        row = tl.program_id(1).to(tl.int64)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < CHW

        t = row % T
        b = row // T

        x_base = row * CHW
        cur = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0)
        # Multiply row by 2 in int64 first so 2 * CHW cannot overflow int32.
        packed_base = (row * 2) * CHW
        tl.store(packed_ptr + packed_base + offs, cur, mask=mask)

        if t == 0:
            if HAS_PREV:
                past = tl.load(prev_ptr + b * CHW + offs, mask=mask, other=0.0)
            else:
                past = tl.zeros((BLOCK,), dtype=cur.dtype)
        else:
            past = tl.load(x_ptr + (row - 1) * CHW + offs, mask=mask, other=0.0)
        tl.store(packed_ptr + packed_base + CHW + offs, past, mask=mask)

        if t == T - 1:
            tl.store(carry_out_ptr + b * CHW + offs, cur, mask=mask)


def _forward_memblock_fused(layer, x, b, index, carry):
    """Pack current and past frames for ``layer`` and release temporaries promptly."""
    x_c = x if x.is_contiguous() else x.contiguous()
    bt, c, h, w = x_c.shape
    # TemporalGrow multiplies the frame count between MemBlock groups.
    t = bt // b
    chw = c * h * w
    prev = carry.get(index)
    has_prev = prev is not None
    if has_prev and not prev.is_contiguous():
        prev = prev.contiguous()
    packed = torch.empty((bt, 2 * c, h, w), dtype=x_c.dtype, device=x_c.device)
    # Ping-pong carry buffer avoids allocating every chunk after the first.
    spare_key = (index, "spare")
    carry_out = carry.pop(spare_key, None)
    if carry_out is None or carry_out.shape != (b, c, h, w):
        carry_out = torch.empty((b, c, h, w), dtype=x_c.dtype, device=x_c.device)
    block = 1024
    # Place spatial tiles on grid.x (limit 2^31-1) instead of grid.y (65,535).
    grid = (triton.cdiv(chw, block), bt)
    with torch.cuda.device(x_c.device):
        _taehv_pack_memblock_kernel[grid](
            x_c,
            prev if has_prev else x_c,
            packed,
            carry_out,
            T=t,
            CHW=chw,
            HAS_PREV=has_prev,
            BLOCK=block,
        )
    if has_prev:
        carry[spare_key] = prev
    carry[index] = carry_out
    return layer.forward_packed(x_c, packed)


def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class Block(nn.Module):
    def __init__(self, n_in, n_out, use_midblock_gn=False):
        super().__init__()
        self.conv = nn.Sequential(
            conv(n_in, n_out),
            nn.ReLU(),
            conv(n_out, n_out),
            nn.ReLU(),
            conv(n_out, n_out),
        )
        self.skip = (
            nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        )
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            n_gn = n_in * 4
            self.pool = nn.Sequential(
                nn.Conv2d(n_in, n_gn, 1, bias=False),
                nn.GroupNorm(4, n_gn),
                nn.ReLU(inplace=True),
                nn.Conv2d(n_gn, n_in, 1, bias=False),
            )

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def Decoder(latent_channels=4, use_midblock_gn=False, image_channels=3):
    mb_kw = dict(use_midblock_gn=use_midblock_gn)
    return nn.Sequential(
        Clamp(),
        conv(latent_channels, 64),
        nn.ReLU(),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        Block(64, 64, **mb_kw),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        conv(64, image_channels),
    )


def F16Decoder(latent_channels=64, image_channels=3):
    """16x spatial upscaling with wider low-res stages and a 2x2 output patchify."""
    return nn.Sequential(
        Clamp(),
        conv(latent_channels, 256),
        nn.ReLU(),
        Block(256, 256),
        Block(256, 256),
        Block(256, 256),
        nn.Upsample(scale_factor=2),
        conv(256, 128, bias=False),
        Block(128, 128),
        Block(128, 128),
        Block(128, 128),
        nn.Upsample(scale_factor=2),
        conv(128, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv(64, 64, bias=False),
        Block(64, 64),
        conv(64, image_channels * 4),
        nn.PixelShuffle(2),
    )


class TinyImageDecoder(nn.Module):
    """TAESD family."""

    def __init__(self, latent_channels=4):
        super().__init__()
        self.latent_channels = latent_channels
        self.image_channels = 4 if latent_channels == 64 else 3
        channels = 32 if latent_channels == 128 else latent_channels
        decoder = F16Decoder if latent_channels == 64 else Decoder
        kwargs = {"image_channels": self.image_channels}
        if latent_channels == 128:
            kwargs["use_midblock_gn"] = True
        self.decoder = decoder(channels, **kwargs)

    def decode(self, latents):
        video = latents.ndim == 5
        if video:
            b, c, t, h, w = latents.shape
            latents = latents.transpose(1, 2).reshape(b * t, c, h, w)
        if self.latent_channels == 128:
            # FLUX.2 diffusion latents are 2x2-patchified; the decoder is not.
            n, _, h, w = latents.shape
            latents = latents.reshape(n, 32, 2, 2, h, w)
            latents = latents.permute(0, 1, 4, 2, 5, 3).reshape(n, 32, h * 2, w * 2)
        pixels = self.decoder(latents).clamp(0, 1)
        if video:
            pixels = pixels.reshape(b, t, *pixels.shape[1:]).transpose(1, 2)
        return pixels


class MemBlock(nn.Module):
    def __init__(self, channels, leaky=False):
        super().__init__()

        def activation():
            return nn.LeakyReLU(0.2, inplace=True) if leaky else nn.ReLU(inplace=True)

        self.conv = nn.Sequential(
            conv(channels * 2, channels),
            activation(),
            conv(channels, channels),
            activation(),
            conv(channels, channels),
        )
        self.act = activation()

    def forward(self, x, past):
        return self.act(self.conv(torch.cat((x, past), dim=1)) + x)

    def forward_packed(self, x, packed):
        return self.act(self.conv(packed) + x)


class TemporalGrow(nn.Module):
    def __init__(self, channels, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(channels, channels * stride, 1, bias=False)

    def forward(self, x):
        _, c, h, w = x.shape
        return self.conv(x).reshape(-1, c, h, w)


class TinyVideoDecoder(nn.Module):
    """TAEHV family.

    Frames run through each layer together, a chunk of latent frames at a time;
    every memory block sees the previous frame's input, carried across chunks,
    which is the reference frame-by-frame recurrence.
    """

    def __init__(self, latent_channels=16):
        super().__init__()
        self.latent_channels = latent_channels
        self.patch_size = {24: 2, 32: 2, 48: 2, 128: 4}.get(latent_channels, 1)
        self.temporal_ratio = 8 if latent_channels == 128 else 4
        self.is_h3 = latent_channels == 24
        leaky = latent_channels == 32

        def activation():
            return nn.LeakyReLU(0.2, inplace=True) if leaky else nn.ReLU(inplace=True)

        decoder = [Clamp(), conv(latent_channels, 256), activation()]
        strides = (2, 2, 2) if latent_channels == 128 else (1, 2, 2)
        for channels, next_channels, stride in zip(
            (256, 128, 64), (128, 64, 64), strides
        ):
            decoder.extend(
                [
                    MemBlock(channels, leaky),
                    MemBlock(channels, leaky),
                    MemBlock(channels, leaky),
                    nn.Upsample(scale_factor=2),
                    TemporalGrow(channels, stride),
                    conv(channels, next_channels, bias=False),
                ]
            )
        decoder.extend([activation(), conv(64, 3 * self.patch_size**2)])
        self.decoder = nn.Sequential(*decoder)

    def _decode_chunk(self, x, carry):
        """Run one chunk [B, T, C, H, W] through every layer, updating ``carry``."""
        b = x.shape[0]
        x = x.flatten(0, 1)
        use_fused = (
            _HAS_TRITON
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )
        for index, layer in enumerate(self.decoder):
            if isinstance(layer, MemBlock):
                if use_fused:
                    x = _forward_memblock_fused(layer, x, b, index, carry)
                else:
                    frames = x.unflatten(0, (b, -1))
                    first = carry.get(index)
                    if first is None:
                        first = torch.zeros_like(frames[:, :1])
                    past = torch.cat((first, frames[:, :-1]), dim=1)
                    # a copy, so the carry does not pin the whole chunk
                    carry[index] = frames[:, -1:].clone()
                    x = layer(x, past.flatten(0, 1))
            else:
                x = layer(x)
        x = F.pixel_shuffle(x, self.patch_size)
        return x.unflatten(0, (b, -1))

    def decode(self, latents, chunk_frames=None):
        if (
            latents.ndim != 5
            or latents.shape[1] != self.latent_channels
            or latents.shape[2] < 1
        ):
            raise ValueError(
                f"Tiny video latents must be [B,{self.latent_channels},T,H,W] with T >= 1"
            )
        frames = latents.transpose(1, 2)
        chunk_frames = chunk_frames or frames.shape[1]
        carry = {}
        x = torch.cat(
            [
                self._decode_chunk(chunk, carry)
                for chunk in frames.split(chunk_frames, dim=1)
            ],
            dim=1,
        )
        trim = self.temporal_ratio - 1
        if self.is_h3 and latents.shape[2] != 1:
            # MiniMax-H3 decodes 17-frame clips, 5 latent frames each.
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, -x.shape[1] % 20))
            x = x.unflatten(1, (-1, 20))[:, :, trim:].flatten(1, 2)
            x = x[:, :-12]
        else:
            x = x[:, trim:]
        return x.transpose(1, 2).clamp(0, 1)
