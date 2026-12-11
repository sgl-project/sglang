"""Shared non-capturing prefill scratch slab for ROCm gfx950.

Large eager-prefill temporaries whose lifetimes never overlap (FP4 indexer
prefill logits, DCP KV all-gather output, and k3_a4w4_moe intermediate y)
share one per-device uint8 slab. This avoids both PyTorch caching-allocator
segment fragmentation (which previously forced hipFree/empty_cache calls) and
holding 3x separate multi-GiB persistent slabs in VRAM.
"""

from __future__ import annotations

import torch

_PREFILL_SCRATCH_SLAB: dict[torch.device, torch.Tensor] = {}


def get_prefill_scratch_bytes(device: torch.device, nbytes: int) -> torch.Tensor:
    """Return a contiguous uint8 view of length ``nbytes`` (512-B aligned at 0).

    Inside CUDA graph capture or for small buffers (<= 64 MiB), allocates a
    normal temporary tensor so captured graphs never alias mutable global state.
    """
    if nbytes <= 64 * 1024 * 1024 or torch.cuda.is_current_stream_capturing():
        return torch.empty((nbytes,), dtype=torch.uint8, device=device)
    buf = _PREFILL_SCRATCH_SLAB.get(device)
    if buf is None or buf.numel() < nbytes:
        _PREFILL_SCRATCH_SLAB.pop(device, None)
        del buf
        if nbytes <= 2 * (1024**3):
            cap = 2 * (1024**3)
        elif nbytes <= 4 * (1024**3):
            cap = 4 * (1024**3)
        else:
            step = 512 * 1024 * 1024
            cap = ((nbytes + step - 1) // step) * step
        buf = torch.empty((cap,), dtype=torch.uint8, device=device)
        _PREFILL_SCRATCH_SLAB[device] = buf
    return buf[:nbytes]
