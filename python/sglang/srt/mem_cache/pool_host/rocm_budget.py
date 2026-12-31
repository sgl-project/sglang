"""ROCm host-pool budgets: the amdgpu driver pins host memory only up to its TTM
page limit, and hipHostMalloc'd pools only up to the GTT left free, past which
hipHostMalloc fails while RAM is still free. Off gfx950 only the GTT bound applies."""

from __future__ import annotations

import logging
import resource
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    hip_host_memory_is_gtt,
)
from sglang.srt.utils import is_gfx95_supported, is_hip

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


# Host mappings of the draft pools built after the Mamba pool in this budget scope.
_draft_sidecar_lengths: ContextVar[tuple[int, ...]] = ContextVar(
    "hicache_draft_sidecar_lengths", default=()
)


@contextmanager
def reserve_draft_sidecars(mapping_lengths: Sequence[int]):
    """Have clamp_mamba_pool leave room for these mappings. The draft pools have as
    many slots as the target's KV, so unlike the Mamba pool they cannot shrink."""
    token = _draft_sidecar_lengths.set(tuple(mapping_lengths))
    try:
        yield
    finally:
        _draft_sidecar_lengths.reset(token)


def _sync_cache_group_min(value: int) -> int:
    """Minimum of ``value`` over the ranks of this PP stage that share its radix
    cache: the groups UnifiedRadixCache reduces over (attention-CP, then
    attention-TP, else the DP rank's TP group). They build the same host pools,
    so each calls this once per Mamba pool.
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return value
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        groups = [
            group
            for group in (parallel.attn_cp_group, parallel.attn_tp_group)
            if group is not None and group.world_size > 1
        ]
        if not groups:
            # get_dp_tp_group(): one rank per cache under pure attention DP.
            dp_tp_group = (
                parallel.attn_tp_group
                if parallel.attn_dp_enabled
                else parallel.tp_group
            )
            if dp_tp_group is not None and dp_tp_group.world_size > 1:
                groups = [dp_tp_group]
    except RuntimeError:
        return value
    tensor = torch.tensor(value, dtype=torch.int64)
    for group in groups:
        torch.distributed.all_reduce(
            tensor, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
    return int(tensor.item())


def _resize(pool: MambaPoolHost, page_num: int) -> None:
    pool.page_num = page_num
    pool.size = page_num * pool.page_size


def _fits(pool: MambaPoolHost, page_num: int, budget: tuple[int, int]) -> bool:
    """Whether ``budget`` holds the pool at ``page_num`` pages and then the draft
    pools. Books both, in the order they are built, in a scope of its own."""
    _resize(pool, page_num)
    with base.host_memory_budget_scope(budget):
        for mapping_lengths in (
            pool.get_mapping_lengths(),
            _draft_sidecar_lengths.get(),
        ):
            allocation_bytes, available_bytes = base.host_memory_preflight(
                mapping_lengths, pool.allocator, pool._buffer_device
            )
            if allocation_bytes > available_bytes:
                return False
    return True


def _largest_fitting_page_num(pool: MambaPoolHost) -> int:
    """Most pages, up to the requested count, this rank's budget can hold beside
    the draft pools; 0 if not even one fits. Leaves the budget unbooked, and
    binary-searches because hugepage rounding makes the size non-linear."""
    budget = base._host_memory_budget.get()
    if budget is None:
        budget = base.host_memory_budget_plain_hugetlb(
            pool.allocator, pool._buffer_device
        )
    requested = pool.page_num
    if _fits(pool, requested, budget):
        return requested
    low, high = 0, requested  # low fits (0 trivially); high does not.
    while high - low > 1:
        middle = (low + high) // 2
        if _fits(pool, middle, budget):
            low = middle
        else:
            high = middle
    return low


def clamp_mamba_pool(pool: MambaPoolHost, host_size: float) -> None:
    """On gfx950 a ratio-sized Mamba host pool that does not fit takes what the
    pinnable budget leaves rather than failing. Every rank sharing the radix
    cache takes the smallest size, since they must expose the same capacity.
    Only resizes the pool; the caller books it once afterwards."""
    if not is_hip() or host_size > 0:
        return
    requested = pool.page_num
    # The collective runs on every HIP rank: the architecture and whether the pool
    # fits are rank-local. Other GPUs do not shrink by themselves: they offer what
    # the ratio requested.
    page_num = _sync_cache_group_min(
        _largest_fitting_page_num(pool) if is_gfx95_supported() else requested
    )
    if page_num == 0:
        # Raised on every rank of the group, not only on the one without room.
        raise ValueError(
            "Not enough host memory available for one HiCache Mamba state slot, and "
            "the draft's host pools if any, on a rank sharing this cache. Please "
            "reduce the size of the hierarchical cache."
        )
    _resize(pool, page_num)
    if page_num < requested:
        logger.warning(
            "HiCache Mamba host pool clamped to %d state slots (%.2f GB) from the "
            "%d the host-to-device ratio requested: the smallest capacity among the "
            "ranks sharing this cache.",
            pool.size,
            pool.size * pool.size_per_token / 1e9,
            requested * pool.page_size,
        )


def sync_mamba_slots_across_pp(pool: Optional[MambaPoolHost]) -> None:
    """Let every PP stage use the smallest stage's Mamba slot count: stages own
    different state layers, so the clamp can leave them different sizes.

    Collective over PP. Call it once per stage after all host pools are built, with
    None on a stage that has no Mamba pool: a per-pool call would hang there. A
    larger pool keeps its memory and leaves the slots above the minimum unused."""
    if not is_hip() or not torch.distributed.is_initialized():
        return
    from sglang.srt.runtime_context import get_parallel

    pp_group = get_parallel().pp_group
    if pp_group.world_size <= 1:
        return
    no_limit = torch.iinfo(torch.int64).max
    slots = torch.tensor(no_limit if pool is None else pool.size, dtype=torch.int64)
    torch.distributed.all_reduce(
        slots, op=torch.distributed.ReduceOp.MIN, group=pp_group.cpu_group
    )
    if pool is not None and slots.item() < pool.size:
        logger.warning(
            "HiCache Mamba host pool uses %d of its %d state slots: the smallest "
            "pool among the PP stages.",
            slots.item(),
            pool.size,
        )
        pool.limit_slots(int(slots.item()))
