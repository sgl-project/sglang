"""Device-to-host copies of preprocessed multimodal features."""

import threading

import torch

# Above glibc's 32 MiB mmap threshold every pageable copy target is fresh memory,
# which the driver faults in on one thread; above it, stage through pinned memory.
_STAGING_BYTES = 32 << 20


class _PinnedStaging(threading.local):
    def __init__(self):
        self.buffer = None


_staging = _PinnedStaging()


def copy_to_host(tensor: torch.Tensor) -> torch.Tensor:
    """Same values as ``tensor.cpu()``; staged copies come back contiguous."""
    if tensor.device.type != "cuda" or tensor.nbytes <= _STAGING_BYTES:
        return tensor.cpu()
    src = tensor.contiguous().view(-1).view(torch.uint8)
    out = torch.empty(tensor.shape, dtype=tensor.dtype)
    dst = out.view(-1).view(torch.uint8)
    if _staging.buffer is None:
        _staging.buffer = torch.empty(
            _STAGING_BYTES, dtype=torch.uint8, pin_memory=True
        )
    for start in range(0, src.numel(), _STAGING_BYTES):
        end = min(start + _STAGING_BYTES, src.numel())
        chunk = _staging.buffer[: end - start]
        chunk.copy_(src[start:end])
        dst[start:end].copy_(chunk)
    return out
