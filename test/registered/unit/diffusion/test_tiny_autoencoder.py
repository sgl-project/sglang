# SPDX-License-Identifier: Apache-2.0
"""CPU-only network checks for the diffusion light decoders."""

import sys
from collections import deque

import pytest
import torch
from torch.nn import functional as F

from sglang.multimodal_gen.runtime.models.vaes.tiny_autoencoder import (
    MemBlock,
    TemporalGrow,
    TinyImageDecoder,
    TinyVideoDecoder,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


@pytest.fixture(scope="module", autouse=True)
def single_threaded_cpu():
    # tiny per-frame convolutions spend more time scheduling threads than computing
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _reference_video_decode(net: TinyVideoDecoder, latents: torch.Tensor):
    """The frame-by-frame TAEHV recurrence (madebyollin/taehv, sequential mode)."""
    layers, b = net.decoder, latents.shape[0]
    memory = [None] * len(layers)
    queue = deque((frame, 0) for frame in latents.transpose(1, 2).unbind(1))
    out = []
    while queue:
        x, i = queue.popleft()
        if i == len(layers):
            out.append(F.pixel_shuffle(x, net.patch_size))
            continue
        layer = layers[i]
        if isinstance(layer, MemBlock):
            past = torch.zeros_like(x) if memory[i] is None else memory[i]
            memory[i] = x
            queue.appendleft((layer(x, past), i + 1))
        elif isinstance(layer, TemporalGrow):
            grown = layer(x).reshape(b, layer.stride, *x.shape[1:])
            for frame in reversed(grown.unbind(1)):
                queue.appendleft((frame, i + 1))
        else:
            queue.appendleft((layer(x), i + 1))
    x = torch.stack(out, dim=1)
    trim = net.temporal_ratio - 1
    if net.is_h3 and latents.shape[2] != 1:
        x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, -x.shape[1] % 20))
        x = x.unflatten(1, (-1, 20))[:, :, trim:].flatten(1, 2)[:, :-12]
    else:
        x = x[:, trim:]
    return x.transpose(1, 2).clamp(0, 1)


@pytest.mark.parametrize("channels", [16, 24, 32, 48, 128])
@pytest.mark.parametrize("chunk_frames", [1, 2, None])
def test_chunked_video_decode_matches_frame_recurrence(channels, chunk_frames):
    torch.manual_seed(0)
    net = TinyVideoDecoder(channels).eval().double()
    z = torch.randn(2, channels, 7, 2, 3, dtype=torch.float64)
    with torch.inference_mode():
        expected = _reference_video_decode(net, z)
        actual = net.decode(z, chunk_frames=chunk_frames)
        separately = torch.cat([net.decode(s) for s in z.split(1)])
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(separately, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("channels", [16, 24, 48, 128])
def test_video_frame_counts(channels):
    net = TinyVideoDecoder(channels).eval()
    with torch.inference_mode():
        frames = [
            net.decode(torch.randn(1, channels, t, 1, 1)).shape[2] for t in (1, 2)
        ]
    ratio = net.temporal_ratio
    assert frames[0] == 1
    assert frames[1] == (5 if channels == 24 else 2 * ratio - (ratio - 1))


@pytest.mark.parametrize("channels", [4, 16, 64, 128])
def test_image_decoder_layouts(channels):
    net = TinyImageDecoder(channels).eval()
    z = torch.randn(1, channels, 2, 1, 2)
    with torch.inference_mode():
        frames = net.decode(z)
        separately = torch.stack([net.decode(z[:, :, t]) for t in range(2)], dim=2)
    torch.testing.assert_close(frames, separately)
    assert frames.shape[1] == (4 if channels == 64 else 3)
    assert frames.min() >= 0 and frames.max() <= 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
