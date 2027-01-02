"""Keep part of device memory outside the torch caching allocator while serving (ROCm)."""

import logging
import math

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_GIB = 1 << 30


def torch_memory_cap_bytes(*, reserve_bytes: int, reserved: int, free: int) -> int:
    """Allocator cap that leaves ``reserve_bytes`` of the currently free memory to others.

    Never below what torch already holds: when less than ``reserve_bytes`` is free, the
    cap is ``reserved`` (everything still free stays outside torch).
    """
    return reserved + max(free - reserve_bytes, 0)


def apply_torch_memory_reserve() -> None:
    """Cap the caching allocator so SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB stays free outside torch.

    Called once when serving starts, after the pools are allocated and graphs captured,
    in each scheduler process for its own device. Allocations made outside torch while
    serving (HSA scratch for kernels with a private segment, late code objects, ROCr
    internals) then find memory instead of failing; past the cap torch frees cached
    blocks, and raises its own out-of-memory error once nothing cached is left.
    """
    gb = envs.SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB.get()
    if not math.isfinite(gb) or gb < 0:
        raise ValueError(
            f"SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB must be >= 0, got {gb}"
        )
    if gb == 0 or not torch.cuda.is_available() or torch.version.hip is None:
        return
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    reserve_bytes = int(gb * _GIB)
    if free < reserve_bytes:
        logger.warning(
            "SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB=%s but only %.2f GiB is free; keeping that",
            gb,
            free / _GIB,
        )
    cap = torch_memory_cap_bytes(
        reserve_bytes=reserve_bytes, reserved=reserved, free=free
    )
    fraction = min(cap / total, 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    logger.info(
        "Torch allocator capped at %.2f GiB of %.2f GiB (torch holds %.2f GiB; "
        "%.2f GiB kept outside torch)",
        cap / _GIB,
        total / _GIB,
        reserved / _GIB,
        (reserved + free - cap) / _GIB,
    )
