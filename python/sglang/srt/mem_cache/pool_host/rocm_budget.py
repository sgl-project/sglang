"""ROCm host-pool budgets: the amdgpu driver pins host memory only up to its TTM
page limit, and hipHostMalloc'd pools only up to the GTT left free, past which
hipHostMalloc fails while RAM is still free. Off gfx950 only the GTT bound applies."""

from __future__ import annotations

import logging
import resource
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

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


def _mamba_host_ratio_override() -> Optional[float]:
    return envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.get() if is_gfx95_supported() else None


def mamba_host_ratio(hicache_ratio: float) -> float:
    """The Mamba host pool's host-to-device ratio: SGLANG_HICACHE_MAMBA_HOST_RATIO
    when set on gfx950, else ``hicache_ratio``."""
    ratio = _mamba_host_ratio_override()
    return hicache_ratio if ratio is None else ratio


def mamba_host_ratio_scale_raw() -> float:
    """The positive scale, including when rebalancing a fixed host-size budget."""
    scale = envs.SGLANG_HICACHE_MAMBA_HOST_RATIO_SCALE.get()
    if not scale > 0:
        raise ValueError(
            f"SGLANG_HICACHE_MAMBA_HOST_RATIO_SCALE must be positive, got {scale}"
        )
    return scale


def mamba_host_ratio_scale() -> float:
    """The ratio-mode scale; 1.0 when an explicit gfx950 ratio takes precedence."""
    scale = mamba_host_ratio_scale_raw()
    return scale if _mamba_host_ratio_override() is None else 1.0


def clamp_mamba_pool(
    pool: MambaPoolHost, host_size: float, allocation_bytes: int, available_bytes: int
) -> tuple[int, int]:
    """On gfx950 a ratio-sized Mamba host pool that does not fit takes what the
    pinnable budget left rather than failing: shrink it to ``available_bytes`` and
    return its new preflight. Any other pool's preflight is returned unchanged."""
    if not (
        is_gfx95_supported() and allocation_bytes > available_bytes and host_size <= 0
    ):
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
