# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Configuration, alignment, topology, and descriptor helpers for
`HiCacheNixlSegment`."""

from __future__ import annotations

import os
import re
import threading
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheStorageConfig,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host import HostKVCache

DEFAULT_ALIGN_BYTES = 4096
ALIGN_BYTES = DEFAULT_ALIGN_BYTES

_RING_NAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_ring_name(name: str) -> str:
    cleaned = _RING_NAME_SAFE_RE.sub("_", str(name)).strip("._")
    return cleaned or "ring"


def _align_up(n: int, align: int = DEFAULT_ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _crc32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _coalesce_parts(parts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge physically contiguous (ptr, size) DRAM slices within a page into 1 I/O."""
    if len(parts) <= 1:
        return parts
    out = [parts[0]]
    for ptr, sz in parts[1:]:
        p_ptr, p_sz = out[-1]
        if p_ptr + p_sz == ptr:
            out[-1] = (p_ptr, p_sz + sz)
        else:
            out.append((ptr, sz))
    return out


def _coalesce_xfer_descs(
    mem_descs: List[Tuple[int, int, int]],
    file_descs: List[Tuple[int, int, int]],
    max_io_bytes: int = 4 * 1024 * 1024,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """Coalesce adjacent descriptors that are contiguous in BOTH DRAM and segment FD."""
    if len(mem_descs) <= 1:
        return mem_descs, file_descs
    out_m = [mem_descs[0]]
    out_f = [file_descs[0]]
    for m, f in zip(mem_descs[1:], file_descs[1:]):
        pm_addr, pm_sz, pm_dev = out_m[-1]
        pf_off, pf_sz, pf_fd = out_f[-1]
        m_addr, m_sz, m_dev = m
        f_off, f_sz, f_fd = f
        if (
            pm_dev == m_dev
            and pf_fd == f_fd
            and pm_addr + pm_sz == m_addr
            and pf_off + pf_sz == f_off
            and pm_sz + m_sz <= max_io_bytes
        ):
            out_m[-1] = (pm_addr, pm_sz + m_sz, pm_dev)
            out_f[-1] = (pf_off, pf_sz + f_sz, pf_fd)
        else:
            out_m.append(m)
            out_f.append(f)
    return out_m, out_f


def _probe_pool_page_bytes(
    host_pool: HostKVCache, align_bytes: int = DEFAULT_ALIGN_BYTES
) -> int:
    """Measure the exact aligned byte footprint of one page for any HostKVCache pool."""
    try:
        page_size = int(getattr(host_pool, "page_size", 1) or 1)
        if hasattr(host_pool, "get_page_buffer_meta"):
            idx = torch.arange(page_size, dtype=torch.int64)
            _, size_list = host_pool.get_page_buffer_meta(idx)
            if size_list:
                return _align_up(int(sum(size_list)), align_bytes)
    except Exception:
        pass
    try:
        sample = host_pool.get_dummy_flat_data_page()
        nbytes = int(sample.numel() * sample.element_size())
        del sample
        if nbytes > 0:
            return _align_up(nbytes, align_bytes)
    except Exception:
        pass
    return _align_up(1024 * 1024, align_bytes)


def _probe_bounce_spec(
    host_pool: HostKVCache, align_bytes: int = DEFAULT_ALIGN_BYTES
) -> Tuple[int, int, torch.dtype]:
    """Return (aligned_page_bytes, raw_page_bytes, flat_page_dtype) for bounce mode.

    Preserving raw_page_bytes and flat_page_dtype ensures set_from_flat_data_page()
    receives the exact unpadded shape and native dtype even when O_DIRECT pads the
    on-disk slot up to align_bytes.
    """
    try:
        sample = host_pool.get_dummy_flat_data_page()
        raw_bytes = int(sample.numel() * sample.element_size())
        dtype = sample.dtype
        del sample
        if raw_bytes > 0:
            return _align_up(raw_bytes, align_bytes), raw_bytes, dtype
    except Exception:
        pass
    aligned = _probe_pool_page_bytes(host_pool, align_bytes)
    return aligned, aligned, torch.uint8


def _is_rank_replicated(storage_config: HiCacheStorageConfig) -> bool:
    if hasattr(storage_config, "is_rank_replicated"):
        return bool(storage_config.is_rank_replicated)
    return bool(getattr(storage_config, "is_mla_model", False))


def _is_storage_writer(storage_config: HiCacheStorageConfig) -> bool:
    override = getattr(storage_config, "storage_writer_override", None)
    if override is not None:
        return bool(override)
    if hasattr(storage_config, "is_storage_writer"):
        return bool(storage_config.is_storage_writer)
    if not _is_rank_replicated(storage_config):
        return True
    tp = int(getattr(storage_config, "tp_rank", 0) or 0)
    dcp = int(getattr(storage_config, "dcp_rank", 0) or 0)
    return tp == dcp


def _storage_tp_rank(storage_config: HiCacheStorageConfig) -> int:
    if _is_rank_replicated(storage_config):
        return int(getattr(storage_config, "dcp_rank", 0) or 0)
    return int(getattr(storage_config, "tp_rank", 0) or 0)


def _rank_subdir_name(storage_config: HiCacheStorageConfig) -> str:
    """Generate a per-shard subdirectory name on the local node.

    Preserves `rank_{tp_rank}` for standard single-PP/DP/CP GQA/MHA deployments.
    For rank-replicated MLA models (where SGLang skips backup on follower TP
    ranks and only the DCP writer rank writes), all ranks in the replicated
    group share `rank_{dcp_rank}` (e.g. `rank_0` when `dcp_size == 1`).
    """
    dp = int(getattr(storage_config, "dp_rank", 0) or 0)
    pp = int(getattr(storage_config, "pp_rank", 0) or 0)
    cp = int(getattr(storage_config, "attn_cp_rank", 0) or 0)
    tp = _storage_tp_rank(storage_config)
    if dp == 0 and pp == 0 and cp == 0:
        return f"rank_{tp}"
    return f"rank_dp{dp}_pp{pp}_cp{cp}_tp{tp}"


def _normalize_storage_dirs(
    extra: dict, storage_config: HiCacheStorageConfig
) -> List[str]:
    """Resolve one or more mount paths (`storage_dirs` list/CSV or `storage_dir`)."""
    raw = extra.get("storage_dirs")
    if raw is None:
        env_dirs = os.environ.get("SGLANG_HICACHE_NIXL_SEGMENT_STORAGE_DIRS", "")
        if env_dirs:
            raw = [d.strip() for d in env_dirs.split(",") if d.strip()]
    if isinstance(raw, str):
        raw = [d.strip() for d in raw.split(",") if d.strip()]
    if not raw:
        single = extra.get(
            "storage_dir",
            os.environ.get(
                "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR",
                "/tmp/hicache_nixl_segment",
            ),
        )
        raw = [single]
    subdir = _rank_subdir_name(storage_config)
    rank_dirs = [os.path.join(d, subdir) for d in raw]
    for d in rank_dirs:
        os.makedirs(d, exist_ok=True)
    return rank_dirs


@dataclass
class HiCacheNixlSegmentConfig:
    """Configurable parameters for `HiCacheNixlSegment` (parsed from `extra_config`)."""

    # Storage paths & sizing
    rank_dirs: List[str]
    align_bytes: int = DEFAULT_ALIGN_BYTES
    segment_bytes: int = 64 * 1024 * 1024
    max_capacity_bytes: int = 350 * (1024**3)
    prealloc_segments: int = 8
    min_nvme_segments: int = 2

    # Persistence, WAL & durability
    persist_index: bool = True
    clear_on_close: bool = False
    wal_buffer_bytes: int = 256 * 1024
    wal_compact_bytes: int = 64 * 1024 * 1024
    wal_compact_wraps: int = 64
    wal_checksum: bool = True
    wal_fsync: bool = False
    kv_cache_dtype: Optional[str] = None
    metadata_fingerprint: Optional[str] = None

    # I/O engine, polling, safety & fallbacks
    use_uring: bool = True
    use_direct_io: bool = True
    allow_io_backend_fallback: bool = True
    allow_direct_io_fallback: bool = True
    nixl_sync_mode: str = "rw"
    max_io_bytes: int = 4 * 1024 * 1024
    bounce_batch_size: int = STORAGE_BATCH_SIZE
    poll_yield_after_iters: int = 256
    poll_sleep_us: int = 50
    wait_timeout_s: float = 0.005
    max_open_fds_safety_ratio: float = 0.75
    strict_fd_check: bool = False

    @classmethod
    def from_extra_config(
        cls,
        extra: Optional[dict],
        storage_config: HiCacheStorageConfig,
    ) -> "HiCacheNixlSegmentConfig":
        ex = extra or {}

        align_bytes = int(ex.get("align_bytes", DEFAULT_ALIGN_BYTES))
        if align_bytes < 512 or not _is_power_of_two(align_bytes):
            raise ValueError(
                f"align_bytes must be a power of two >= 512 (got {align_bytes})"
            )

        if "segment_bytes" in ex and ex["segment_bytes"] is not None:
            segment_bytes = _align_up(int(ex["segment_bytes"]), align_bytes)
        else:
            seg_mb = float(ex.get("segment_size_mb", 64))
            if seg_mb <= 0:
                raise ValueError(f"segment_size_mb must be > 0 (got {seg_mb})")
            segment_bytes = _align_up(int(seg_mb * 1024 * 1024), align_bytes)

        max_cap_gb = float(ex.get("max_capacity_gb", 350.0))
        if max_cap_gb <= 0:
            raise ValueError(f"max_capacity_gb must be > 0 (got {max_cap_gb})")
        max_capacity_bytes = int(max_cap_gb * (1024**3))

        persist_index = bool(ex.get("persist_index", True))
        clear_on_close = bool(ex.get("clear_on_close", not persist_index))
        wal_buffer_bytes = max(4096, int(ex.get("wal_buffer_kb", 256)) * 1024)
        wal_compact_bytes_mb = float(ex.get("wal_compact_bytes_mb", 64.0))
        wal_compact_bytes = (
            max(0, int(wal_compact_bytes_mb * 1024 * 1024))
            if wal_compact_bytes_mb > 0
            else 0
        )
        wal_compact_wraps = max(0, int(ex.get("wal_compact_wraps", 64)))
        wal_checksum = bool(ex.get("wal_checksum", True))
        wal_fsync = bool(ex.get("wal_fsync", False))

        max_io_bytes = _align_up(
            max(align_bytes, int(float(ex.get("max_io_size_mb", 4)) * 1024 * 1024)),
            align_bytes,
        )
        bounce_batch_size = max(1, int(ex.get("bounce_batch_size", STORAGE_BATCH_SIZE)))
        poll_yield_after_iters = max(0, int(ex.get("poll_yield_after_iters", 256)))
        poll_sleep_us = max(0, int(ex.get("poll_sleep_us", 50)))
        wait_timeout_s = max(0.0005, float(ex.get("wait_timeout_s", 0.005)))

        nixl_sync_mode = str(ex.get("nixl_sync_mode", "rw")).lower()
        if nixl_sync_mode not in ("rw", "strict", "none"):
            raise ValueError(
                f"nixl_sync_mode must be 'rw', 'strict', or 'none' (got {nixl_sync_mode!r})"
            )

        safety_ratio = float(ex.get("max_open_fds_safety_ratio", 0.75))
        if not (0.05 <= safety_ratio <= 1.0):
            raise ValueError(
                f"max_open_fds_safety_ratio must be in [0.05, 1.0] (got {safety_ratio})"
            )

        min_nvme_segments = max(2, int(ex.get("min_nvme_segments", 2)))
        rank_dirs = _normalize_storage_dirs(ex, storage_config)

        return cls(
            rank_dirs=rank_dirs,
            align_bytes=align_bytes,
            segment_bytes=segment_bytes,
            max_capacity_bytes=max_capacity_bytes,
            prealloc_segments=max(0, int(ex.get("prealloc_segments", 8))),
            min_nvme_segments=min_nvme_segments,
            persist_index=persist_index,
            clear_on_close=clear_on_close,
            wal_buffer_bytes=wal_buffer_bytes,
            wal_compact_bytes=wal_compact_bytes,
            wal_compact_wraps=wal_compact_wraps,
            wal_checksum=wal_checksum,
            wal_fsync=wal_fsync,
            kv_cache_dtype=ex.get("kv_cache_dtype"),
            metadata_fingerprint=ex.get("metadata_fingerprint"),
            use_uring=bool(ex.get("use_uring", True)),
            use_direct_io=bool(ex.get("use_direct_io", True)),
            allow_io_backend_fallback=bool(ex.get("allow_io_backend_fallback", True)),
            allow_direct_io_fallback=bool(ex.get("allow_direct_io_fallback", True)),
            nixl_sync_mode=nixl_sync_mode,
            max_io_bytes=max_io_bytes,
            bounce_batch_size=bounce_batch_size,
            poll_yield_after_iters=poll_yield_after_iters,
            poll_sleep_us=poll_sleep_us,
            wait_timeout_s=wait_timeout_s,
            max_open_fds_safety_ratio=safety_ratio,
            strict_fd_check=bool(ex.get("strict_fd_check", False)),
        )


@dataclass
class _HybridPoolCtx:
    host_pool: HostKVCache
    is_zero_copy: bool
    page_bytes: int
    bounce_set: Optional[torch.Tensor] = None
    bounce_get: Optional[torch.Tensor] = None
    bounce_page_bytes: int = 0
    bounce_raw_bytes: int = 0
    bounce_dtype: torch.dtype = torch.uint8
    bounce_lock: threading.Lock = field(default_factory=threading.Lock)
