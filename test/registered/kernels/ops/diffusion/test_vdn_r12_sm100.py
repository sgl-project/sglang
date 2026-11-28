# SPDX-License-Identifier: Apache-2.0
"""Correctness and dispatch tests for VDN-H3 spatial convolution on SM100."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import vdn_spatial_conv as spatial_kernel
from sglang.multimodal_gen.runtime.models.dits import minimax_h3_vdn as vdn
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires NVIDIA SM100",
)


@requires_sm100
@pytest.mark.parametrize(
    "frames,grid,sliced,interleaved",
    [
        (35, (24, 42), True, True),
        (70, (42, 24), True, True),
        (35, (24, 42), False, True),
        (35, (24, 32), False, True),
        (1, (1, 1), False, True),
        (7, (15, 27), False, True),
        (111, (27, 43), False, True),
        (3, (13, 7), True, False),
    ],
)
@torch.inference_mode()
def test_spatial_matches_cudnn(frames, grid, sliced, interleaved, monkeypatch):
    height, width = grid
    generator = torch.Generator(device="cuda").manual_seed(42)
    qkv = torch.randn(
        (frames * height * width, 3, 56, 128),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    # Checks whether the function correctly processes non-zero offsets
    conv = vdn.VDNShortConv((58 if sliced else 56) * 128, ("k", "v")).to(
        device="cuda", dtype=torch.bfloat16
    )
    heads = slice(1, 57) if sliced else None

    calls = []
    original = spatial_kernel.vdn_spatial_conv

    def observed(tokens, weight, *args):
        calls.append((tokens.data_ptr(), weight.storage_offset()))
        return original(tokens, weight, *args)

    monkeypatch.setattr(spatial_kernel, "vdn_spatial_conv", observed)

    for slot, proj in ((1, "k"), (2, "v")):
        for suffix in ("sp", "tm"):
            getattr(conv, f"{proj}_{suffix}")["weight"].normal_(
                std=0.1, generator=generator
            )

        tokens = qkv[:, slot]
        if not interleaved:
            tokens = tokens.contiguous()
        assert tokens.stride() == (21504 if interleaved else 7168, 128, 1)
        before = len(calls)
        expected, expected_tm = conv.spatial(
            proj, tokens, frames, grid, heads=heads, fused=False
        )
        assert len(calls) == before

        actual, actual_tm = conv.spatial(
            proj, tokens, frames, grid, heads=heads, fused=True
        )
        assert torch.equal(actual_tm.view(torch.int16), expected_tm.view(torch.int16))

        assert calls[before:] == [(tokens.data_ptr(), 128 * 25 if sliced else 0)]
        assert actual.shape == expected.shape
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
            f"{proj}: spatial mismatch, frames={frames}, grid={grid}"
        )
        del actual, expected


@torch.inference_mode()
def test_spatial_fallback(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported input entered the R12 kernel")

    monkeypatch.setattr(spatial_kernel, "vdn_spatial_conv", unexpected)

    # Small FP32 convolution, deliberately not an R12 dispatch shape.
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue

        conv = vdn.VDNShortConv(96, ("k", "v")).to(device=device, dtype=torch.float32)

        qkv = torch.randn(42, 3, 3, 32, device=device)

        for slot, proj in ((1, "k"), (2, "v")):
            # Initialize the spatial and temporal convolution weights.
            # Otherwise uninitialized weights may produce NaNs.
            for suffix in ("sp", "tm"):
                weight = getattr(conv, f"{proj}_{suffix}")["weight"]
                weight.normal_(std=0.1)

            tokens = qkv[:, slot].transpose(1, 2)

            reference, reference_tm = conv.spatial(proj, tokens, 2, (7, 3), fused=False)

            candidate, candidate_tm = conv.spatial(proj, tokens, 2, (7, 3), fused=True)

            assert torch.equal(candidate, reference)
            assert torch.equal(candidate_tm, reference_tm)


@requires_sm100
def test_spatial_dispatch_guards(monkeypatch):
    frames, height, width = 35, 24, 42

    # Realistic QKV metadata; no random initialization needed.
    qkv = torch.empty(
        (frames * height * width, 3, 56, 128),
        device="cuda",
        dtype=torch.bfloat16,
    )
    tokens = qkv[:, 1]

    weights = torch.empty(
        (7168, 1, 5, 5),
        device="cuda",
        dtype=torch.bfloat16,
    )

    predicate = vdn._can_use_vdn_spatial_conv

    # Training/gradient-enabled execution is unsupported.
    with torch.enable_grad():
        assert not predicate(tokens, weights, frames, (height, width))

    with torch.inference_mode():
        # Our validated input must be accepted.
        assert predicate(tokens, weights, frames, (height, width))

        # Invalid dimensions or a mismatched row count.
        assert not predicate(tokens, weights, 0, (height, width))
        assert not predicate(tokens, weights, frames, (0, width))
        assert not predicate(tokens, weights, 30, (height, width))

        # Same shape with a transposed channel layout, or the wrong weight count.
        transposed = tokens.reshape(-1, 128, 56).transpose(1, 2)
        assert not predicate(transposed, weights, frames, (height, width))
        assert not predicate(tokens, weights[:-1], frames, (height, width))

        # Noncontiguous convolution weights.
        assert not predicate(tokens, weights.transpose(2, 3), frames, (height, width))

        # Wrong weight dtype or device.
        assert not predicate(tokens, weights.float(), frames, (height, width))
        assert not predicate(tokens, weights.cpu(), frames, (height, width))

        # Pretend we're on a different GPU architecture.
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda device: (12, 0),
        )
        assert not predicate(tokens, weights, frames, (height, width))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
