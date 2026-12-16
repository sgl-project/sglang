"""Test bindings separately from the CUDA 13 skip in test_kvcacheio.py."""

import pytest
import torch
from sgl_kernel.kvcacheio import (
    get_device_accessible_ptr,
    transfer_embedding_ranges_direct,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


def test_get_device_accessible_ptr():
    """Pinned host views and device tensors must resolve to usable addresses."""
    device = torch.cuda.current_device()
    host = torch.empty(16, dtype=torch.uint8, pin_memory=True)
    ptr = get_device_accessible_ptr(host, device)
    assert ptr != 0
    assert get_device_accessible_ptr(host[4:], device) == ptr + 4
    gpu = torch.empty_like(host, device="cuda")
    assert get_device_accessible_ptr(gpu, device) == gpu.data_ptr()


@pytest.mark.skipif(torch.version.hip is not None, reason="No ROCm range-copy binding")
def test_transfer_embedding_ranges_round_trip():
    """Both copy directions must dispatch through the installed native binding."""
    src = torch.arange(24, dtype=torch.float32).reshape(6, 4).pin_memory()
    dst = torch.full_like(src, -1, pin_memory=True)
    gpu = torch.empty((3, 4), dtype=src.dtype, device="cuda")
    transfer_embedding_ranges_direct(src, gpu, [4, 1], [0, 2], [2, 1])
    transfer_embedding_ranges_direct(gpu, dst, [0, 2], [1, 5], [2, 1])
    torch.cuda.synchronize()
    expected = torch.full_like(src, -1)
    expected[1:3] = src[4:6]
    expected[5] = src[1]
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
