# SPDX-License-Identifier: Apache-2.0
"""Pinned expert storage with CUDA views for runners that preserve weight pointers."""

from __future__ import annotations

import torch

_MIN_FREE_GPU_FRACTION = 1 / 16


class _HostMemoryOwner:
    def __init__(self, host: torch.Tensor):
        # PyTorch retains this owner, keeping the host allocation pinned for all views.
        self.host = host
        self.__cuda_array_interface__ = {
            "shape": (host.numel() * host.element_size(),),
            "typestr": "|u1",
            "data": (host.data_ptr(), False),
            "version": 3,
        }


def host_backed_like(
    tensor: torch.Tensor, *, context: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aliased CUDA/CPU views; writes must use the CPU view to avoid D2D copies."""
    num_bytes = tensor.numel() * tensor.element_size()
    location = (
        f"Host-backed experts ({context}, device={tensor.device}, "
        f"requested={num_bytes / 2**30:.2f} GiB / {num_bytes} bytes)"
    )
    # Host mappings need GPU page tables; exhausting headroom can stall the driver.
    free_bytes, total_bytes = torch.cuda.mem_get_info(tensor.device)
    if free_bytes < total_bytes * _MIN_FREE_GPU_FRACTION:
        raise RuntimeError(
            f"{location}: only {free_bytes / 2**30:.1f} GiB of GPU memory is free, "
            f"under the {total_bytes * _MIN_FREE_GPU_FRACTION / 2**30:.1f} GiB "
            "kept as headroom; keep fewer expert layers in GPU memory."
        )
    try:
        # Model construction runs under a default CUDA device.
        host = (
            torch.empty(num_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            .view(tensor.dtype)
            .view(tensor.shape)
        )
        with torch.cuda.device(tensor.device):
            raw = torch.as_tensor(_HostMemoryOwner(host))
        device_view = raw.view(tensor.dtype).view(tensor.shape)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{location}: allocation or CUDA mapping failed: {exc}"
        ) from exc
    if device_view.data_ptr() != host.data_ptr() or not device_view.is_cuda:
        raise RuntimeError(f"{location}: device view did not alias the host memory")
    return device_view, host
