"""Kimi image preprocessing on a GPU: CPU resize fallback, memory bound, OOM."""

import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sglang.srt.multimodal.processors import kimi_k25
from sglang.srt.multimodal.processors.kimi_k25 import _resize_bicubic_if_needed
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _natural_image(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = (
        127
        + 60 * np.sin(2 * np.pi * xx / (width / 7.3))
        + 50 * np.cos(2 * np.pi * yy / (height / 5.1))
    )
    edges = 255.0 * ((xx // 9 + yy // 7) % 2)
    tex = 30.0 * np.sin(xx * 12.9898 + yy * 78.233)
    img = np.clip(0.55 * base + 0.30 * edges + 0.15 * (127 + tex), 0, 255)
    return np.stack(
        [img, np.roll(img, 13, axis=0), np.roll(img, 29, axis=1)], axis=-1
    ).astype(np.uint8)


@pytest.mark.parametrize(
    "source_hw, target_hw",
    [
        ((1200, 1600), (600, 800)),
        ((1200, 1600), (840, 1120)),
        ((4032, 3024), (2576, 1932)),
    ],
)
def test_cpu_fallback_matches_gpu_resize(source_hw, target_hw):
    """Same source on the GPU, resized there and through the CPU fallback:
    within one pixel level everywhere, and mostly bit-exact."""
    x = torch.from_numpy(_natural_image(*source_hw)).permute(2, 0, 1).unsqueeze(0)
    x = x.cuda()

    gpu = _resize_bicubic_if_needed(x, *target_hw, max_gpu_resize_pixels=None)
    real_interpolate = F.interpolate
    resize_devices = []

    def record_interpolate(image, *args, **kwargs):
        resize_devices.append(image.device.type)
        return real_interpolate(image, *args, **kwargs)

    with patch.object(kimi_k25.F, "interpolate", side_effect=record_interpolate):
        cpu = _resize_bicubic_if_needed(x, *target_hw, max_gpu_resize_pixels=0)

    assert resize_devices == ["cpu"]
    assert gpu.is_cuda and cpu.device == x.device
    diff = (gpu.float() - cpu.float()).abs()
    assert diff.max().item() <= 1.0
    assert (diff == 0).float().mean().item() > 0.7


def _norm_tensors():
    return (
        torch.full((1, 3, 1, 1), 1 / 127.5, device="cuda"),
        torch.full((1, 3, 1, 1), -1.0, device="cuda"),
    )


def test_preprocess_peak_is_output_plus_one_sub_batch(monkeypatch):
    """Sub-batches write into the preallocated output, so the peak above the
    inputs is the output plus one sub-batch, whatever the image count; keeping
    every sub-batch's patches and concatenating them at the end doubles it."""
    budget = 256 * 1024 * 1024
    monkeypatch.setattr(kimi_k25, "_GPU_PREPROCESS_CHUNK_BYTES", budget)
    image = torch.from_numpy(_natural_image(1200, 1600)).permute(2, 0, 1)
    config = kimi_k25.navit_resize_config(1600, 1200, 14, 2, 16384, 512, None)
    scale, bias = _norm_tensors()

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    pixel_values, _ = kimi_k25._gpu_preprocess_images(
        [image.contiguous()] * 16,
        [config] * 16,
        scale,
        bias,
        14,
        max_gpu_resize_pixels=None,
    )
    torch.cuda.synchronize()

    peak = torch.cuda.max_memory_allocated() - base
    assert peak <= pixel_values.nbytes + budget


def test_real_gpu_oom_falls_back_after_releasing_memory():
    """A real allocator OOM mid-request is caught, and the failed attempt's GPU
    tensors are freed before the CPU path runs."""
    image = torch.from_numpy(_natural_image(4000, 6000)).permute(2, 0, 1)
    config = kimi_k25.navit_resize_config(6000, 4000, 14, 2, 16384, 512, None)
    scale, bias = _norm_tensors()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    allocated_at_fallback = []

    def cpu_fn():
        allocated_at_fallback.append(torch.cuda.memory_allocated())
        return "cpu"

    # Room for the output and the uint8 source, not for its fp32 copy.
    headroom = 128 * 1024 * 1024
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        (torch.cuda.memory_reserved() + headroom) / total
    )
    try:
        result = kimi_k25._run_with_cpu_fallback(
            lambda: kimi_k25._gpu_preprocess_images(
                [image.contiguous()],
                [config],
                scale,
                bias,
                14,
                max_gpu_resize_pixels=None,
            ),
            cpu_fn,
            1,
        )
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)

    assert result == "cpu"
    assert allocated_at_fallback == [base]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
