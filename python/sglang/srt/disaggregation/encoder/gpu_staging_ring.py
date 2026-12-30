from __future__ import annotations

import logging
import threading
import time
from typing import Any, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.embedding_store import EmbeddingStore

logger = logging.getLogger(__name__)

RING_SLICE_ALIGN_BYTES = 256
# Anchor staging buffers whose RDMA unregistration or active PUT quiesce failed.
_RETAINED_STAGING_RING_TENSORS: List[torch.Tensor] = []


def _normalize_device(device: object) -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    elif isinstance(device, str) and device:
        dev = torch.device(device)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        if dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
    return dev


def _align_up(nbytes: int, align: int = RING_SLICE_ALIGN_BYTES) -> int:
    if nbytes <= 0:
        return 0
    return ((int(nbytes) + align - 1) // align) * align


class _StagedRingBatch(msgspec.Struct, frozen=True):
    keys: List[str]
    ptrs: List[int]
    sizes: List[int]
    intervals: Tuple[Tuple[int, int], ...] = ()
    cuda_event: Any = None
    prior_ok: bool = True


class EncoderGpuStagingRing:
    """Pre-registered free-interval staging buffer for single-tier Mooncake encoders.

    Allocates a fixed (default 2 GiB) contiguous buffer permanently registered
    with ``embedding_store`` (CUDA HBM on ``protocol == "rdma"``, pinned CPU
    memory on non-RDMA protocols). Free space is tracked as a sorted list of
    non-overlapping ``(lo, hi)`` byte intervals with First-Fit per-image
    allocation and immediate out-of-order coalescing on release -- eliminating
    both virtual-cursor wrap-around false rejections and head-of-line blocking.
    """

    def __init__(
        self,
        embedding_store: Optional[EmbeddingStore],
        dtype: torch.dtype = torch.bfloat16,
        device: object = "cuda",
        ring_size_bytes: Optional[int] = None,
        ring_size_mb: Optional[float] = None,
    ) -> None:
        self.embedding_store = embedding_store
        self.dtype = dtype

        store_cfg = getattr(embedding_store, "config", None)
        store_proto = str(getattr(store_cfg, "protocol", "") or "").strip().lower()
        if store_proto and store_proto != "rdma":
            self.device = torch.device("cpu")
            pin_cpu = torch.cuda.is_available()
        else:
            self.device = _normalize_device(device)
            pin_cpu = False

        if ring_size_bytes is not None:
            resolved_bytes = int(ring_size_bytes)
        elif ring_size_mb is not None:
            resolved_bytes = int(float(ring_size_mb) * 1024 * 1024)
        else:
            mb = int(envs.MOONCAKE_GPU_STAGING_RING_MB.get())
            resolved_bytes = max(0, mb) * 1024 * 1024

        self.capacity_bytes = _align_up(max(RING_SLICE_ALIGN_BYTES, resolved_bytes))
        if self.device.type == "cpu":
            self.ring_tensor: Optional[torch.Tensor] = torch.empty(
                (self.capacity_bytes,),
                dtype=torch.uint8,
                device=self.device,
                pin_memory=pin_cpu,
            )
        else:
            self.ring_tensor = torch.empty(
                (self.capacity_bytes,),
                dtype=torch.uint8,
                device=self.device,
            )
        self._base_ptr = int(self.ring_tensor.data_ptr())
        self._registered = False
        self._close_timeout_s = 5.0
        try:
            if self.embedding_store is not None and self.capacity_bytes > 0:
                self.embedding_store.register_buffer(self.ring_tensor)
                self._registered = True
        except BaseException:
            self.ring_tensor = None
            raise

        self._cond = threading.Condition()
        self._free_intervals: List[Tuple[int, int]] = [(0, self.capacity_bytes)]
        self._active_puts = 0
        self._pending_events: set[Any] = set()
        self._closed = False
        self.stats = {
            "staged_batches": 0,
            "staged_items": 0,
            "staged_bytes": 0,
            "backpressure_waits": 0,
            "sub_batches": 0,
        }
        logger.info(
            "EncoderGpuStagingRing initialized on %s (pinned=%s, protocol=%s): %.2f MiB (registered=%s).",
            self.device,
            pin_cpu,
            store_proto or "default",
            self.capacity_bytes / (1024**2),
            self._registered,
        )

    def _try_alloc_intervals_locked(
        self, aligned_sizes: List[int]
    ) -> Optional[Tuple[Tuple[int, int], ...]]:
        """First-Fit allocate all per-image intervals atomically against a draft copy."""
        draft = list(self._free_intervals)
        allocated: List[Tuple[int, int]] = []
        for sz in aligned_sizes:
            chosen = -1
            for idx, (lo, hi) in enumerate(draft):
                if hi - lo >= sz:
                    chosen = idx
                    break
            if chosen < 0:
                return None
            lo, hi = draft[chosen]
            allocated.append((lo, lo + sz))
            if lo + sz < hi:
                draft[chosen] = (lo + sz, hi)
            else:
                draft.pop(chosen)
        self._free_intervals = draft
        return tuple(allocated)

    def _release_intervals(
        self,
        intervals: Tuple[Tuple[int, int], ...],
        *,
        dec_active: bool = True,
        cuda_event: Any = None,
    ) -> None:
        with self._cond:
            if cuda_event is not None:
                self._pending_events.discard(cuda_event)
            if dec_active:
                self._active_puts = max(0, self._active_puts - 1)
            if intervals:
                merged_src = sorted(self._free_intervals + list(intervals))
                merged: List[Tuple[int, int]] = []
                for lo, hi in merged_src:
                    if merged and merged[-1][1] >= lo:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                    else:
                        merged.append((lo, hi))
                self._free_intervals = merged
            self._cond.notify_all()

    def _stage_single_chunk(
        self,
        keys: List[str],
        normalized: List[torch.Tensor],
        byte_sizes: List[int],
        aligned_sizes: List[int],
        *,
        prior_ok: bool = True,
    ) -> _StagedRingBatch:
        with self._cond:
            while True:
                if self._closed or self.ring_tensor is None:
                    raise RuntimeError("EncoderGpuStagingRing is closed")
                intervals = self._try_alloc_intervals_locked(aligned_sizes)
                if intervals is not None:
                    self._active_puts += 1
                    self.stats["staged_batches"] += 1
                    self.stats["staged_items"] += len(keys)
                    self.stats["staged_bytes"] += sum(byte_sizes)
                    ring_buf = self.ring_tensor
                    break
                self.stats["backpressure_waits"] += 1
                self._cond.wait()

        ptrs: List[int] = []
        cuda_event: Any = None
        try:
            if ring_buf.is_cuda:
                with torch.cuda.device(ring_buf.device):
                    ring_stream = torch.cuda.current_stream(ring_buf.device)
                    for src, (lo, _hi), nbytes in zip(
                        normalized, intervals, byte_sizes
                    ):
                        if src.is_cuda and src.device != ring_buf.device:
                            src_stream = torch.cuda.current_stream(src.device)
                            ring_stream.wait_stream(src_stream)
                            src.record_stream(ring_stream)
                        dst_view = (
                            ring_buf[lo : lo + nbytes]
                            .view(self.dtype)
                            .reshape(src.shape)
                        )
                        dst_view.copy_(src, non_blocking=True)
                        ptrs.append(self._base_ptr + lo)
                    cuda_event = torch.cuda.Event()
                    cuda_event.record(ring_stream)
            else:
                cuda_src_dev = next((s.device for s in normalized if s.is_cuda), None)
                if cuda_src_dev is not None:
                    use_non_blocking = ring_buf.is_pinned()
                    with torch.cuda.device(cuda_src_dev):
                        copy_stream = torch.cuda.current_stream(cuda_src_dev)
                        for src, (lo, _hi), nbytes in zip(
                            normalized, intervals, byte_sizes
                        ):
                            if src.is_cuda and use_non_blocking:
                                src.record_stream(copy_stream)
                            dst_view = (
                                ring_buf[lo : lo + nbytes]
                                .view(self.dtype)
                                .reshape(src.shape)
                            )
                            dst_view.copy_(src, non_blocking=use_non_blocking)
                            ptrs.append(self._base_ptr + lo)
                        cuda_event = torch.cuda.Event()
                        cuda_event.record(copy_stream)
                else:
                    for src, (lo, _hi), nbytes in zip(
                        normalized, intervals, byte_sizes
                    ):
                        dst_view = (
                            ring_buf[lo : lo + nbytes]
                            .view(self.dtype)
                            .reshape(src.shape)
                        )
                        dst_view.copy_(src, non_blocking=False)
                        ptrs.append(self._base_ptr + lo)
            if cuda_event is not None:
                with self._cond:
                    self._pending_events.add(cuda_event)
        except BaseException:
            if cuda_event is not None:
                try:
                    cuda_event.synchronize()
                except Exception:
                    pass
            self._release_intervals(intervals, dec_active=True, cuda_event=cuda_event)
            raise

        return _StagedRingBatch(
            keys=list(keys),
            ptrs=ptrs,
            sizes=list(byte_sizes),
            intervals=intervals,
            cuda_event=cuda_event,
            prior_ok=prior_ok,
        )

    def stage_and_prepare_put(
        self,
        keys: List[str],
        tensors: List[torch.Tensor],
        *,
        skip_exist_check: bool = True,
    ) -> _StagedRingBatch:
        """Copy ViT output slices into free staging intervals and record a CUDA event.

        If ``sum(aligned_sizes) > self.capacity_bytes`` (while every single image
        fits within ``self.capacity_bytes``), leading sub-batches are flushed
        immediately and only the final sub-batch is returned for async PUT.
        """
        if len(keys) != len(tensors):
            raise ValueError(
                f"keys/tensors length mismatch: {len(keys)} vs {len(tensors)}"
            )
        if not keys:
            return _StagedRingBatch(keys=[], ptrs=[], sizes=[])

        normalized: List[torch.Tensor] = []
        byte_sizes: List[int] = []
        aligned_sizes: List[int] = []
        for raw in tensors:
            src = raw.detach()
            if src.ndim != 2:
                src = src.reshape(-1, src.shape[-1])
            if src.dtype != self.dtype:
                src = src.to(dtype=self.dtype)
            nbytes = int(src.numel() * src.element_size())
            if nbytes <= 0:
                raise ValueError(
                    f"Empty embedding tensor with shape={tuple(src.shape)}"
                )
            aligned = _align_up(nbytes)
            if aligned > self.capacity_bytes:
                raise ValueError(
                    f"Single embedding slice ({nbytes} B, aligned {aligned} B) exceeds "
                    f"EncoderGpuStagingRing capacity ({self.capacity_bytes} B)"
                )
            normalized.append(src)
            byte_sizes.append(nbytes)
            aligned_sizes.append(aligned)

        chunks: List[Tuple[int, int]] = []
        start = 0
        acc = 0
        for i, sz in enumerate(aligned_sizes):
            if i > start and acc + sz > self.capacity_bytes:
                chunks.append((start, i))
                start = i
                acc = sz
            else:
                acc += sz
        chunks.append((start, len(keys)))

        if len(chunks) > 1:
            self.stats["sub_batches"] += len(chunks)
            for lo, hi in chunks[:-1]:
                sub_staged = self._stage_single_chunk(
                    keys[lo:hi],
                    normalized[lo:hi],
                    byte_sizes[lo:hi],
                    aligned_sizes[lo:hi],
                )
                if not self.finish_staged_put(
                    sub_staged, skip_exist_check=skip_exist_check
                ):
                    return _StagedRingBatch(keys=[], ptrs=[], sizes=[], prior_ok=False)

        last_lo, last_hi = chunks[-1]
        return self._stage_single_chunk(
            keys[last_lo:last_hi],
            normalized[last_lo:last_hi],
            byte_sizes[last_lo:last_hi],
            aligned_sizes[last_lo:last_hi],
            prior_ok=True,
        )

    def finish_staged_put(
        self,
        staged: _StagedRingBatch,
        *,
        skip_exist_check: bool = True,
    ) -> bool:
        """Wait for staging CUDA event, write once to Mooncake Store, and free intervals."""
        if not staged.keys:
            if staged.cuda_event is not None:
                try:
                    staged.cuda_event.synchronize()
                except Exception:
                    logger.exception("Failed to synchronize empty staged CUDA event")
            if staged.intervals or staged.cuda_event is not None:
                self._release_intervals(
                    staged.intervals, dec_active=True, cuda_event=staged.cuda_event
                )
            return bool(staged.prior_ok)

        put_ok = bool(staged.prior_ok)
        event_synced = staged.cuda_event is None
        try:
            if staged.cuda_event is not None:
                staged.cuda_event.synchronize()
                event_synced = True
            store = self.embedding_store
            if store is None:
                put_ok = False
            elif put_ok:
                results = store.batch_put(
                    staged.keys,
                    staged.ptrs,
                    staged.sizes,
                    skip_exist_check=skip_exist_check,
                )
                if len(results) != len(staged.keys) or not all(results):
                    put_ok = False
        except Exception:
            logger.exception("Failed PUT from EncoderGpuStagingRing to Mooncake Store")
            put_ok = False
        finally:
            self._release_intervals(
                staged.intervals,
                dec_active=True,
                cuda_event=staged.cuda_event if event_synced else None,
            )
        return put_ok

    def close(self, timeout: Optional[float] = None) -> bool:
        """Drain active PUTs, sync pending CUDA events, unregister MR, and release memory.

        If active PUTs fail to quiesce, pending CUDA events fail to synchronize, or
        ``unregister_buffer`` fails/returns non-zero, retains ``ring_tensor`` and
        registration tracking so RDMA peers never access freed memory.
        """
        wait_s = (
            float(self._close_timeout_s)
            if timeout is None
            else max(0.0, float(timeout))
        )
        deadline = time.monotonic() + wait_s
        with self._cond:
            if self._closed and self.ring_tensor is None:
                return True
            self._closed = True
            self._cond.notify_all()
            while self._active_puts > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._cond.wait(timeout=remaining):
                    if self._active_puts > 0:
                        logger.error(
                            "Timed out waiting for %d active staging PUT(s) during "
                            "EncoderGpuStagingRing.close(); retaining staging buffer "
                            "and RDMA registration to prevent UAF.",
                            self._active_puts,
                        )
                        if (
                            self.ring_tensor is not None
                            and self.ring_tensor not in _RETAINED_STAGING_RING_TENSORS
                        ):
                            _RETAINED_STAGING_RING_TENSORS.append(self.ring_tensor)
                        return False
            pending_events = list(self._pending_events)

        for ev in pending_events:
            try:
                ev.synchronize()
            except Exception:
                logger.error(
                    "Failed to synchronize pending CUDA event during "
                    "EncoderGpuStagingRing.close(); retaining staging buffer to prevent UAF.",
                    exc_info=True,
                )
                if (
                    self.ring_tensor is not None
                    and self.ring_tensor not in _RETAINED_STAGING_RING_TENSORS
                ):
                    _RETAINED_STAGING_RING_TENSORS.append(self.ring_tensor)
                return False
            with self._cond:
                self._pending_events.discard(ev)

        if (
            self.ring_tensor is not None
            and self.ring_tensor.is_cuda
            and torch.cuda.is_available()
        ):
            try:
                torch.cuda.current_stream(self.ring_tensor.device).synchronize()
            except Exception:
                logger.error(
                    "Failed to synchronize CUDA stream during "
                    "EncoderGpuStagingRing.close(); retaining staging buffer to prevent UAF.",
                    exc_info=True,
                )
                if self.ring_tensor not in _RETAINED_STAGING_RING_TENSORS:
                    _RETAINED_STAGING_RING_TENSORS.append(self.ring_tensor)
                return False

        store = self.embedding_store
        if self._registered and self.ring_tensor is not None:
            if store is None or not hasattr(store, "unregister_buffer"):
                logger.error(
                    "Cannot unregister staging buffer during EncoderGpuStagingRing.close(): "
                    "store unregister_buffer is unavailable; retaining staging buffer "
                    "and registration tracking to prevent UAF."
                )
                if self.ring_tensor not in _RETAINED_STAGING_RING_TENSORS:
                    _RETAINED_STAGING_RING_TENSORS.append(self.ring_tensor)
                return False
            try:
                res = store.unregister_buffer(self.ring_tensor)
            except Exception:
                logger.error(
                    "Failed to unregister staging buffer during EncoderGpuStagingRing.close(); "
                    "retaining staging buffer and registration tracking to prevent UAF.",
                    exc_info=True,
                )
                if self.ring_tensor not in _RETAINED_STAGING_RING_TENSORS:
                    _RETAINED_STAGING_RING_TENSORS.append(self.ring_tensor)
                return False
            if res is False or (
                isinstance(res, int) and not isinstance(res, bool) and res != 0
            ):
                logger.error(
                    "store.unregister_buffer returned %r during EncoderGpuStagingRing.close(); "
                    "retaining staging buffer and registration tracking to prevent UAF.",
                    res,
                )
                if self.ring_tensor not in _RETAINED_STAGING_RING_TENSORS:
                    _RETAINED_STAGING_RING_TENSORS.append(self.ring_tensor)
                return False
            self._registered = False

        self.ring_tensor = None
        return True
