# SPDX-License-Identifier: Apache-2.0
"""Pinned expert storage with CUDA views for runners that preserve weight pointers."""

from __future__ import annotations

import math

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


def host_backed_empty(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
    context: str,
    zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aliased CUDA/CPU views; writes must use the CPU view to avoid D2D copies."""
    target_device = (
        torch.get_default_device() if device is None else torch.device(device)
    )
    num_bytes = math.prod(shape) * dtype.itemsize
    location = (
        f"Host-backed experts ({context}, device={target_device}, "
        f"requested={num_bytes / 2**30:.2f} GiB / {num_bytes} bytes)"
    )
    if target_device.type != "cuda":
        raise ValueError(f"{location}: requires a CUDA device, got {target_device}.")
    # Host mappings need GPU page tables; exhausting headroom can stall the driver.
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(target_device)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(f"{location}: CUDA memory query failed: {exc}") from exc
    min_free_bytes = total_bytes * _MIN_FREE_GPU_FRACTION
    if free_bytes < min_free_bytes:
        raise RuntimeError(
            f"{location}: only {free_bytes / 2**30:.1f} GiB of GPU memory is free, "
            f"under the {min_free_bytes / 2**30:.1f} GiB "
            "kept as headroom; keep fewer expert layers in GPU memory."
        )
    try:
        # Model construction runs under a default CUDA device.
        raw_host = torch.empty(
            num_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        if zero:
            raw_host.zero_()
        host = raw_host.view(dtype).view(shape)
        with torch.cuda.device(target_device):
            raw = torch.as_tensor(_HostMemoryOwner(host))
    except RuntimeError as exc:
        raise RuntimeError(
            f"{location}: allocation or CUDA mapping failed: {exc}"
        ) from exc
    device_view = raw.view(dtype).view(shape)
    if device_view.data_ptr() != host.data_ptr() or not device_view.is_cuda:
        raise RuntimeError(f"{location}: device view did not alias the host memory")
    return device_view, host


def host_backed_like(
    tensor: torch.Tensor, *, context: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aliased CUDA/CPU views; writes must use the CPU view to avoid D2D copies."""
    return host_backed_empty(
        tuple(tensor.shape),
        dtype=tensor.dtype,
        device=tensor.device,
        context=context,
    )


def allocate_host_backed_weight(
    layer: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    zero: bool = False,
) -> torch.Tensor:
    """Allocate a host-backed expert stack and record its CPU alias on ``layer``."""
    ep_rank = getattr(layer, "moe_ep_rank", None)
    layer_id = getattr(layer, "layer_id", None)
    device_view, host = host_backed_empty(
        shape,
        dtype=dtype,
        context=f"rank={ep_rank}, layer={layer_id}, stack={name}",
        zero=zero,
    )
    layer._host_backed_weights[name] = host
    return device_view
