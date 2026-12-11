"""ROCm host-pool budgets: the amdgpu driver pins host memory only up to its TTM
page limit, and hipHostMalloc'd pools only up to the GTT left free, past which
hipHostMalloc fails while RAM is still free. Off gfx950 only the GTT bound applies."""

from __future__ import annotations

import logging
import math
import os
import resource
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence, Union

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

MAMBA_HOST_DTYPE_ENV: str = "SGLANG_HICACHE_MAMBA_HOST_DTYPE"
_VALID_MAMBA_HOST_DTYPES = frozenset(
    {"", "auto", "native", "fp32", "float32", "bf16", "bfloat16", "int8"}
)


class MambaHostTemporalSpec(NamedTuple):
    """Resolved host storage specification for MambaPoolHost temporal states."""

    mode: str  # "native" | "bf16" | "int8"
    dtype: torch.dtype
    scale_shape: tuple[int, ...]
    scale_dtype: torch.dtype


def mamba_host_temporal_dtype_env() -> str:
    """Return the normalized value of SGLANG_HICACHE_MAMBA_HOST_DTYPE."""
    raw = os.environ.get(MAMBA_HOST_DTYPE_ENV, "").strip().lower()
    if raw not in _VALID_MAMBA_HOST_DTYPES:
        raise ValueError(
            f"Unsupported {MAMBA_HOST_DTYPE_ENV}={raw!r}; "
            "expected one of 'fp32', 'bf16', 'int8' (or unset/'native')."
        )
    return raw


def resolve_mamba_host_temporal_spec(
    device_dtype: torch.dtype,
    temporal_state_shape: Sequence[int],
    *,
    env_override: Optional[str] = None,
) -> MambaHostTemporalSpec:
    """Resolve host temporal buffer dtype and optional Int8 scale layout.

    The active GPU MambaPool remains at its native dtype (e.g. FP32 for
    ReplaySSM), while host temporal checkpoints can be compressed to:
      - ``"fp32"`` / unset / ``"native"``: match ``device_dtype`` (no cast)
      - ``"bf16"``: BF16 host temporal (2x smaller than FP32)
      - ``"int8"``: per-(head, k) symmetric Int8 + FP32 scale over dim=-2
        (~3.88x smaller temporal than FP32, matching MambaCheckpointPool)
    """
    shape = tuple(int(s) for s in temporal_state_shape)
    if env_override is None:
        raw = mamba_host_temporal_dtype_env()
    else:
        raw = env_override.strip().lower()
        if raw not in _VALID_MAMBA_HOST_DTYPES:
            raise ValueError(
                f"Unsupported {MAMBA_HOST_DTYPE_ENV}={raw!r}; "
                "expected one of 'fp32', 'bf16', 'int8' (or unset/'native')."
            )

    if math.prod(shape) == 0 or raw in ("", "auto", "native", "fp32", "float32"):
        return MambaHostTemporalSpec("native", device_dtype, (), torch.float32)

    if raw in ("bf16", "bfloat16"):
        if device_dtype == torch.float32:
            return MambaHostTemporalSpec("bf16", torch.bfloat16, (), torch.float32)
        return MambaHostTemporalSpec("native", device_dtype, (), torch.float32)

    # raw == "int8"
    if len(shape) < 2 or shape[-2] <= 0 or shape[-1] <= 0:
        logger.warning(
            "%s=int8 requires a >=2D temporal state shape (..., d_v, d_k), "
            "got %s; falling back to %s.",
            MAMBA_HOST_DTYPE_ENV,
            shape,
            "bf16" if device_dtype == torch.float32 else str(device_dtype),
        )
        if device_dtype == torch.float32:
            return MambaHostTemporalSpec("bf16", torch.bfloat16, (), torch.float32)
        return MambaHostTemporalSpec("native", device_dtype, (), torch.float32)

    scale_shape = shape[:-2] + (1, shape[-1])
    return MambaHostTemporalSpec("int8", torch.int8, scale_shape, torch.float32)


def mamba_host_slot_bytes(
    *,
    num_layers: int,
    temporal_state_shape: Sequence[int],
    device_temporal_dtype: torch.dtype,
    conv_state_shapes: Sequence[Sequence[int]],
    conv_dtype: torch.dtype,
    side_state_bytes: int = 0,
    host_dtype_mode: Optional[str] = None,
) -> int:
    """Exact host pinned/GTT bytes per Mamba state slot under the resolved host dtype."""
    spec = resolve_mamba_host_temporal_spec(
        device_temporal_dtype,
        temporal_state_shape,
        env_override=host_dtype_mode,
    )
    temporal_elems = int(math.prod(temporal_state_shape))
    scale_elems = int(math.prod(spec.scale_shape)) if spec.scale_shape else 0
    temporal_bytes = temporal_elems * spec.dtype.itemsize
    scale_bytes = scale_elems * spec.scale_dtype.itemsize
    conv_bytes = sum(int(math.prod(s)) * conv_dtype.itemsize for s in conv_state_shapes)
    return (temporal_bytes + scale_bytes + conv_bytes) * num_layers + side_state_bytes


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
    if page_bytes <= 0:
        return allocation_bytes, available_bytes
    pool.page_num = max(available_bytes // page_bytes, 1)
    pool.size = pool.page_num * pool.page_size
    # Re-check against preflight (hugepage per-mapping rounding can slightly exceed
    # unaligned page_num * page_bytes; back off if needed before booking).
    new_alloc, new_avail = base.host_memory_preflight(
        pool.get_mapping_lengths(),
        pool.allocator,
        pool._buffer_device,
        book=False,
    )
    while new_alloc > new_avail and pool.page_num > 1:
        excess = new_alloc - new_avail
        drop = max((excess + page_bytes - 1) // page_bytes, 1)
        pool.page_num = max(pool.page_num - drop, 1)
        pool.size = pool.page_num * pool.page_size
        new_alloc, new_avail = base.host_memory_preflight(
            pool.get_mapping_lengths(),
            pool.allocator,
            pool._buffer_device,
            book=False,
        )
    logger.warning(
        "HiCache Mamba host pool clamped to %d state slots (%.2f GB, %.2f MB/slot, "
        "temporal_host=%s): %.2f GB requested by the host-to-device ratio, %.2f GB available.",
        pool.size,
        pool.size * pool.size_per_token / 1e9,
        pool.size_per_token / 1e6,
        getattr(pool, "_temporal_host_mode", str(pool.temporal_dtype)),
        allocation_bytes / 1e9,
        available_bytes / 1e9,
    )
    return base.host_memory_preflight(
        pool.get_mapping_lengths(),
        pool.allocator,
        pool._buffer_device,
    )
