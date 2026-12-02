"""Measured HSA runtime reserve for Kimi-K3.1 on gfx950 with SGLANG_ROCM_K3_SDMA_MOE.

HSA allocates queue scratch outside torch on demand, and torch's cache starves it at
128K (HSA_STATUS_ERROR_OUT_OF_RESOURCES). After each extend forward, each rank caps the
caching allocator at total - nontorch - headroom, where nontorch = total - free - torch
reserved. The cap only tightens (by at least 0.25 GiB at a time) and never drops below
the allocated bytes. The server warmup is a chunk-sized prefill, so the cap covers the
largest extend forward before real traffic.
"""

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

_GIB = 1 << 30
_MIN_STEP = _GIB // 4
_cap: Optional[int] = None  # bytes, this process only


def is_enabled() -> bool:
    """The flag is on and no explicit static reserve is set (an explicit value wins)."""
    return bool(
        envs.SGLANG_ROCM_K3_SDMA_MOE.get()
        and envs.SGLANG_ROCM_MEASURED_RESERVE.get()
        and not envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.is_set()
        and is_gfx95_supported()
    )


def cap_bytes(
    total: int, free: int, reserved: int, allocated: int, fraction: float, floor: int
) -> int:
    nontorch = total - free - reserved
    headroom = max(floor, fraction * total)
    return max(int(total - nontorch - headroom), allocated)


def after_extend_forward() -> None:
    global _cap
    if not is_enabled() or torch.cuda.is_current_stream_capturing():
        return
    free, total = torch.cuda.mem_get_info()
    reserved, allocated = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    cap = cap_bytes(
        total,
        free,
        reserved,
        allocated,
        envs.SGLANG_ROCM_MEASURED_RESERVE_HEADROOM.get(),
        envs.SGLANG_ROCM_MEASURED_RESERVE_FLOOR_GB.get() * _GIB,
    )
    if _cap is not None and cap > _cap - _MIN_STEP:
        return
    _cap = cap
    torch.cuda.set_per_process_memory_fraction(min(cap / total, 1.0))
    logger.info(
        "Measured HSA reserve: allocator cap %.2f GiB of %.2f GiB (non-torch %.2f GiB)",
        cap / _GIB,
        total / _GIB,
        (total - free - reserved) / _GIB,
    )


def warmup_prefill_len() -> Optional[int]:
    """Startup warmup prompt length in measured mode: the chunk size, or None."""
    return get_schedule().chunked_prefill_size if is_enabled() else None
