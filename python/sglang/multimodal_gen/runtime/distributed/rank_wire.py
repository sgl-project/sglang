# SPDX-License-Identifier: Apache-2.0
"""Exchange MessagePack data via tensor collectives between local pipeline ranks."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from sglang.srt.utils.media_collectives import _device, gather_values
from sglang.srt.utils.media_wire import MediaDecoder, encode_media


@dataclass(frozen=True)
class TensorMetadata:
    device: str
    dtype: torch.dtype
    size: torch.Size


def export_peer_tensor(t):
    # Only the scalar CUDA handle fields cross ranks. The rebuild operation,
    # tensor class and storage class come from this installation of torch.
    fn, args = reduce_tensor(t)
    if fn is not rebuild_cuda_tensor or args[0] is not torch.Tensor:
        raise TypeError("Expected a dense CUDA peer tensor")
    return (*args[1:4], args[5], *args[7:])


def open_peer_tensor(data, device=None):
    """Map the memory of another process, also of one on another GPU.

    Opening the handle lets ``device`` access the GPU that holds the memory. The call
    cudaDeviceEnablePeerAccess would also create a CUDA context on that GPU, which
    takes time and 0.5 GB.
    """
    size, stride, offset, dtype, *handle = data
    if device is None:
        device = torch.cuda.current_device()
    return rebuild_cuda_tensor(
        torch.Tensor,
        size,
        stride,
        offset,
        torch.storage.TypedStorage,
        dtype,
        device,
        *handle,
    )


def broadcast_values(values, src, group):
    device = _device(group)
    sender = dist.get_rank() == src
    if sender:
        try:
            data = encode_media(values)
            buf = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
        except Exception:
            size = torch.tensor([-1], dtype=torch.int64, device=device)
            dist.broadcast(size, src=src, group=group)
            raise
        size = torch.tensor([len(data)], dtype=torch.int64, device=device)
        dist.broadcast(size, src=src, group=group)
        dist.broadcast(buf, src=src, group=group)
        return
    size = torch.tensor([0], dtype=torch.int64, device=device)
    dist.broadcast(size, src=src, group=group)
    if size.item() < 0:
        raise RuntimeError(f"Rank {src} failed to serialize broadcast values")
    buf = torch.empty(size.item(), dtype=torch.uint8, device=device)
    dist.broadcast(buf, src=src, group=group)
    values[:] = MediaDecoder((TensorMetadata,)).decode(buf.cpu().numpy())


def gather_to_rank(value, output, dst, group):
    gather_values(output, value, group, dst)
