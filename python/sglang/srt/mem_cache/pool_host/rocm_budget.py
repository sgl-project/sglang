"""ROCm host-pool budgets: the amdgpu driver pins host memory only up to its TTM
page limit, and hipHostMalloc'd pools only up to the GTT left free, past which
hipHostMalloc fails while RAM is still free. Off gfx950 only the GTT bound applies."""

from __future__ import annotations

import logging
import resource
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    hip_host_memory_is_gtt,
)
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

logger = logging.getLogger(__name__)

# Per local rank, pinned host memory left to RCCL, AITER and torch.
ROCM_PINNED_RESERVE_BYTES: int = 4 * (1024**3)


def rocm_pinnable_share_bytes(
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]],
) -> Optional[int]:
    """A local rank's share of the host memory the amdgpu driver pins through
    ``allocator``: the TTM page limit on gfx950 (half of RAM by default) and the
    free GTT when the memory is hipHostMalloc'd. None when neither is visible."""
    limits = []
    if is_gfx95_supported():
        limits.append(_ttm_limit_bytes())
    if hip_host_memory_is_gtt(allocator):
        limits.append(_gtt_free_bytes())
    visible_limits = [limit for limit in limits if limit is not None]
    if not visible_limits:
        return None
    ranks = base.ranks_per_host()
    return (min(visible_limits) - ROCM_PINNED_RESERVE_BYTES * ranks) // ranks


def _ttm_limit_bytes() -> Optional[int]:
    try:
        with open("/sys/module/ttm/parameters/pages_limit") as f:
            return int(f.read()) * resource.getpagesize()
    except (OSError, ValueError):
        return None


def _gtt_free_bytes(sysfs_root: Path = Path("/sys/class/drm")) -> Optional[int]:
    """GTT left for hipHostMalloc. Every process's pools are charged to one card's
    GTT whichever GPU it runs on, other engines' included, so take the least free."""
    free = []
    for device in sysfs_root.glob("card*/device"):
        try:
            total = int((device / "mem_info_gtt_total").read_text())
            used = int((device / "mem_info_gtt_used").read_text())
        except (OSError, ValueError):
            continue
        free.append(total - used)
    return min(free, default=None)


def clamp_plain_budget(
    *,
    plain: int,
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]],
) -> int:
    """A rank's plain host budget, bounded by its pinnable share where visible."""
    pinnable = rocm_pinnable_share_bytes(allocator)
    if pinnable is not None:
        plain = min(plain, pinnable)
    return plain


def mamba_host_ratio(hicache_ratio: float) -> float:
    """The Mamba host pool's host-to-device ratio: SGLANG_HICACHE_MAMBA_HOST_RATIO
    when set on gfx950, else ``hicache_ratio``."""
    ratio = envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.get() if is_gfx95_supported() else None
    return hicache_ratio if ratio is None else ratio


def _sync_tp_min_available_bytes(available_bytes: int) -> int:
    """Sync a ratio-sized Mamba host pool's pinnable budget across TP ranks.

    ``available_bytes`` comes from this host's local GTT/TTM limits (see
    ``rocm_pinnable_share_bytes``), which can legitimately differ host to host
    -- e.g. TP spanning two gfx950 hosts where another engine on one host is
    also using GTT. But a TP group's ranks all own the same layers and must
    expose the same host-cache token capacity, or UnifiedRadixCache can evict
    a checkpoint on the rank clamped smaller while its TP peers still match
    it. Take the TP-group minimum so every TP rank clamps to the same size.

    TP (not PP) because every TP rank in a stage always builds the same set
    of host pools (they shard the same layers), so this collective runs the
    same number of times on every TP rank -- unlike PP stages, which can own
    different numbers of Mamba layers (including zero) and so would not
    reliably call this the same number of times. This mirrors the collective
    shape of ``sync_fixed_hicache_size``'s PP-group sync for the fixed-size
    path on this same pool (guard order, tensor dtype, reduce op), scoped to
    TP instead for that reason.
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return available_bytes

    try:
        from sglang.srt.runtime_context import get_parallel

        tp_group = get_parallel().tp_group
    except RuntimeError:
        return available_bytes

    if tp_group.world_size <= 1:
        return available_bytes

    tensor = torch.tensor(available_bytes, dtype=torch.int64)
    torch.distributed.all_reduce(
        tensor, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
    )
    return int(tensor.item())


def clamp_mamba_pool(
    pool: MambaPoolHost, host_size: float, allocation_bytes: int, available_bytes: int
) -> tuple[int, int]:
    """On gfx950 a ratio-sized Mamba host pool that does not fit takes what the
    pinnable budget left rather than failing: shrink it to ``available_bytes``
    (synced to the TP-group minimum, so every TP rank ends up with the same
    capacity) and return its new preflight. Any other pool's preflight is
    returned unchanged."""
    if not (is_gfx95_supported() and host_size <= 0):
        return allocation_bytes, available_bytes
    # Sync unconditionally, before checking this rank's own allocation vs.
    # available bytes: the trigger below is rank-local data, so gating the
    # collective on it would make some ranks call it and others skip it.
    available_bytes = _sync_tp_min_available_bytes(available_bytes)
    if allocation_bytes <= available_bytes:
        return allocation_bytes, available_bytes
    page_bytes = pool.size_per_token * pool.page_size
    pool.page_num = max(available_bytes // page_bytes, 1)
    pool.size = pool.page_num * pool.page_size
    logger.warning(
        "HiCache Mamba host pool clamped to %d state slots (%.2f GB): "
        "%.2f GB requested by the host-to-device ratio, %.2f GB available.",
        pool.size,
        pool.size * pool.size_per_token / 1e9,
        allocation_bytes / 1e9,
        available_bytes / 1e9,
    )
    return base.host_memory_preflight(
        pool.get_mapping_lengths(),
        pool.allocator,
        pool._buffer_device,
    )
