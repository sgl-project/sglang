"""MemFabric-owned host rows for Ascend paged experts."""

from __future__ import annotations

import functools
import logging
import math
import threading
import weakref

import torch

logger = logging.getLogger(__name__)


_GIB = 1 << 30


def layout_key(num_experts: int, rows, scheme_types) -> tuple:
    # W4A4 and W8A8 can share checkpoint shapes but repack to different sizes.
    return (int(num_experts), tuple(rows.items()), scheme_types)


def _estimate_layout_bytes(layout_key: tuple) -> int:
    """Reserve checkpoint rows plus room for scales widened by int4 repacking."""
    num_experts, rows, _ = layout_key
    total = 0
    for name, (shape, dtype) in rows:
        width = dtype.itemsize
        if name.endswith("_weight_scale") and dtype == torch.float32:
            width = torch.int64.itemsize
        size = num_experts * math.prod(shape) * width
        total += ((size + 15) // 16) * 16
    return total


def _probe_sparse_copy(pool, device: torch.device) -> None:
    """Verify MTE sparse_copy is functional before committing the pool."""
    src = torch.zeros(1, dtype=torch.int64, device=device)
    dst = torch.zeros(1, dtype=torch.int64, device=device)
    length = torch.zeros(1, dtype=torch.int32, device=device)
    count = torch.ones(1, dtype=torch.int32, device=device)
    status = pool.sparse_copy(src, dst, length, count, device)
    if status:
        raise RuntimeError(f"Offload.sparse_copy probe returned {status}")
    torch.npu.current_stream(device).synchronize()


class ExpertPool:
    """Process-wide singleton LOCAL MemFabric pool shared by all paged layers."""

    def __init__(self):
        self.device = torch.device("npu", torch.npu.current_device())
        self._lock = threading.Lock()
        self.layout_counts: dict[tuple, int] = {}
        self.mf_offload = None
        self.available = True

    @classmethod
    @functools.lru_cache(maxsize=1)
    def instance(cls) -> ExpertPool:
        return cls()

    def register(self, key):
        with self._lock:
            if self.available and self.mf_offload is None:
                self.layout_counts[key] = self.layout_counts.get(key, 0) + 1

    def _total_pool_bytes(self, nbytes: int, layout_key: tuple | None) -> int:
        # The first repacked layer tells us the exact size for its whole group.
        # Other layouts have only registered their checkpoint rows at this point.
        total = nbytes * self.layout_counts.get(layout_key, 1)
        return total + sum(
            _estimate_layout_bytes(key) * count
            for key, count in self.layout_counts.items()
            if key != layout_key
        )

    def _initialize(self, nbytes: int) -> None:
        from memfabric_hybrid import offload

        pool = offload.Offload()
        config = offload.OffloadConfig()
        config.device_id = self.device.index
        config.scene = offload.Scene.LOCAL
        config.executor = offload.Executor.MTE
        config.reserve_size = config.alloc_size = nbytes
        status = pool.initialize(config)
        if status:
            raise RuntimeError(f"Offload.initialize returned {status}")
        try:
            _probe_sparse_copy(pool, self.device)
        except Exception:
            pool.uninitialize()
            raise
        self.mf_offload = pool
        aligned = ((nbytes + _GIB - 1) // _GIB) * _GIB
        logger.info(
            "Paged experts on %s reserved %d bytes (aligned %d bytes) with MemFabric",
            self.device,
            nbytes,
            aligned,
        )

    def allocate(self, nbytes: int, layout_key: tuple | None = None):
        with self._lock:
            if not self.available:
                return None
            if self.mf_offload is None:
                total_bytes = self._total_pool_bytes(nbytes, layout_key)
                try:
                    self._initialize(total_bytes)
                except Exception as exc:
                    self.available = False
                    self.mf_offload = None
                    logger.warning(
                        "Paged experts on %s using ACL host memory: %s",
                        self.device,
                        exc,
                    )
                    return None
                finally:
                    self.layout_counts.clear()
            # Once the pool is initialized, do not silently fall back to ACL on later layers.
            mf_offload = self.mf_offload
            slab = mf_offload.empty((nbytes,), dtype=torch.uint8)
            ptr = slab.data_ptr()
            try:
                dva = mf_offload.get_dva(ptr)
                if not dva:
                    raise RuntimeError("Offload.get_dva returned a null address")
            except Exception:
                mf_offload.free(ptr)
                raise
            weakref.finalize(
                slab.untyped_storage(), _release, mf_offload, ptr, self.device
            )
            return mf_offload, slab, dva


def _release(mf_offload, ptr, device):
    # sparse_copy receives raw addresses. Host views can outlive their layer while
    # the device stream can still be reading this slab.
    torch.npu.synchronize(device)
    mf_offload.free(ptr)
