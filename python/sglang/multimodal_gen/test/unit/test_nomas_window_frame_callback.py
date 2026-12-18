# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang.multimodal_gen.runtime.models.vaes.nomas import merge_windows, window_starts
from sglang.multimodal_gen.test.unit.test_nomas import tiny_decoder


@pytest.mark.parametrize("length", [8, 13, 21])
def test_stable_prefix_reaches_consumer_before_next_window(length):
    decoder = tiny_decoder()
    starts = window_starts(length, 10, 5)
    positions = [start * 4 for start in starts]
    rng = torch.Generator().manual_seed(71)
    parts = [
        torch.randn(1, 3, min(10, length) * 4, 2, 3, generator=rng) for _ in starts
    ]
    events = []
    received = []

    def render(start):
        events.append(("window", start * 4))
        return parts[starts.index(start)]

    def receive(frames):
        received.append(frames)
        events.append(("frames", frames.shape[2]))

    expected = merge_windows(parts, positions)
    windows = decoder._decode_windows(render, starts, lazy=True)
    assert not events
    result = merge_windows(windows, positions, receive)
    assert torch.equal(result, expected)
    assert torch.equal(torch.cat(received, dim=2), expected)
    ends = positions[1:] + [length * 4]
    assert events == [
        event
        for start, end in zip(positions, ends, strict=True)
        for event in (("window", start), ("frames", end - start))
    ]


def test_multistep_callback_emits_only_final_pixels():
    decoder = tiny_decoder()
    decoder.config.arch_config.num_steps = 2
    latent = torch.randn(1, 32, 12, 1, 1, generator=torch.Generator().manual_seed(11))
    reference = decoder.decode(latent).sample
    frames = []
    output = decoder.decode(latent, on_frames=frames.append).sample
    assert torch.equal(reference, output)
    assert torch.equal(torch.cat(frames, dim=2), reference)
