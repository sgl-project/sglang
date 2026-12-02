"""ROCm host-pool budgets: the amdgpu driver pins host memory only up to its TTM
page limit, and hipHostMalloc'd pools only up to the GTT left free, past which
hipHostMalloc fails while RAM is still free. Off gfx950 only the GTT bound applies."""

from __future__ import annotations

import glob
import logging
import resource
from typing import TYPE_CHECKING, Optional

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.common import hip_owned_host_memory_enabled
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

logger = logging.getLogger(__name__)

# Per local rank, pinned host memory left to RCCL, AITER and torch.
ROCM_PINNED_RESERVE_BYTES: int = 4 * (1024**3)
_TTM_PAGES_LIMIT_PATH = "/sys/module/ttm/parameters/pages_limit"
_GTT_INFO_GLOB = "/sys/class/drm/card*/device/mem_info_gtt_total"


def rocm_pinnable_share_bytes() -> Optional[int]:
    """A local rank's share of the host memory the amdgpu driver can pin, past which
    hipHostMalloc fails while RAM is still free: on gfx950 the TTM page limit (half
    of RAM by default), and the free GTT when the host pools are hipHostMalloc'd.
    None when neither applies or is visible."""
    limits = []
    if is_gfx95_supported():
        limits.append(_ttm_limit_bytes())
    if hip_owned_host_memory_enabled():
        limits.append(_gtt_free_bytes())
    limits = [limit for limit in limits if limit is not None]
    if not limits:
        return None
    ranks = base.ranks_per_host()
    return (min(limits) - ROCM_PINNED_RESERVE_BYTES * ranks) // ranks


def _ttm_limit_bytes() -> Optional[int]:
    try:
        with open(_TTM_PAGES_LIMIT_PATH) as f:
            return int(f.read()) * resource.getpagesize()
    except (OSError, ValueError):
        return None


def _gtt_free_bytes() -> Optional[int]:
    """GTT left for hipHostMalloc. Every process's pools are charged to one card's
    GTT whichever GPU it runs on, other engines' included, so take the least free."""
    free = []
    for total_path in glob.glob(_GTT_INFO_GLOB):
        used_path = total_path.replace("gtt_total", "gtt_used")
        try:
            with open(total_path) as total, open(used_path) as used:
                free.append(int(total.read()) - int(used.read()))
        except (OSError, ValueError):
            continue
    return min(free, default=None)


def clamp_plain_budget(plain: int) -> int:
    """A rank's plain host budget, bounded by its pinnable share where visible."""
    pinnable = rocm_pinnable_share_bytes()
    if pinnable is not None:
        plain = min(plain, pinnable)
    return plain


def mamba_host_ratio(hicache_ratio: float) -> float:
    """The Mamba host pool's host-to-device ratio: SGLANG_HICACHE_MAMBA_HOST_RATIO
    when set on gfx950, else ``hicache_ratio``."""
    ratio = envs.SGLANG_HICACHE_MAMBA_HOST_RATIO.get() if is_gfx95_supported() else None
    return hicache_ratio if ratio is None else ratio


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
