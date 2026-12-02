# SPDX-License-Identifier: Apache-2.0
"""Expert weights kept in page-locked host memory and read by the GPU in place.

A model whose routed experts do not fit in GPU memory can keep some MoE layers'
expert stacks in host memory. The tensor the MoE kernel receives is a CUDA
tensor over that memory: registered host memory has the same address on the
device (unified addressing), so the kernel reads the experts a step routes to
where they are, with no copy and no change to the kernel. Unlike
``--cpu-offload-gb``, nothing is moved per forward; unlike Paged Experts, there
is no GPU slot table, so it composes with expert parallelism and any MoE runner
that preserves weight pointers after loading.
"""

from __future__ import annotations

import torch

# Share of the GPU's memory that must be free before more host memory is mapped
# for the device.
_MIN_FREE_GPU_FRACTION = 1 / 16


class _HostMemoryOwner:
    """Exposes a page-locked host tensor's memory to torch as device memory.
    Torch keeps this object, and so the host tensor and its registration,
    alive as long as any view of the wrapping tensor exists."""

    def __init__(self, host: torch.Tensor):
        self.host = host
        self.__cuda_array_interface__ = {
            "shape": (host.numel() * host.element_size(),),
            "typestr": "|u1",
            "data": (host.data_ptr(), False),
            "version": 3,
        }


def host_backed_like(
    tensor: torch.Tensor, *, context: str = ""
) -> tuple[torch.Tensor, torch.Tensor]:
    """Page-locked host memory shaped like the CUDA `tensor`, as two tensors
    over the same bytes: one on `tensor`'s device, for kernels to read, and one
    on the CPU, to write the weights through.

    Write through the CPU tensor only: a copy into the device view would be
    issued as a device-to-device copy, which host memory is not."""
    num_bytes = tensor.numel() * tensor.element_size()
    location = f"{context}, " if context else ""
    # Mapping host memory for the device takes GPU memory for its page tables.
    # Refuse early when the GPU is nearly full: a driver allocation made with no
    # memory left can stall in the kernel instead of failing.
    free_bytes, total_bytes = torch.cuda.mem_get_info(tensor.device)
    if free_bytes < total_bytes * _MIN_FREE_GPU_FRACTION:
        raise RuntimeError(
            f"Host-backed experts ({location}device={tensor.device}, "
            f"requested={num_bytes / 2**30:.2f} GiB / {num_bytes} bytes): "
            f"only {free_bytes / 2**30:.1f} GiB of GPU memory is free, under "
            f"the {total_bytes * _MIN_FREE_GPU_FRACTION / 2**30:.1f} GiB kept "
            "as headroom; keep fewer expert layers in GPU memory."
        )
    # Page-locked by the driver's own allocator (cudaHostAlloc), which torch
    # rounds up to a power of two; quantized expert stacks are usually one already.
    host = (
        # Explicitly on the CPU: models are built under a default CUDA device.
        torch.empty(num_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        .view(tensor.dtype)
        .view(tensor.shape)
    )
    with torch.cuda.device(tensor.device):
        raw = torch.as_tensor(_HostMemoryOwner(host))
    device_view = raw.view(tensor.dtype).view(tensor.shape)
    if device_view.data_ptr() != host.data_ptr() or not device_view.is_cuda:
        raise RuntimeError(
            f"Host-backed experts ({location}device={tensor.device}, "
            f"requested={num_bytes / 2**30:.2f} GiB / {num_bytes} bytes): "
            "device view did not alias the host memory"
        )
    return device_view, host
