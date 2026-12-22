from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, Deque, List, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.embedding_store import EmbeddingStore

logger = logging.getLogger(__name__)

RING_SLICE_ALIGN_BYTES = 256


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


class _RingLease(msgspec.Struct):
    vstart: int
    vend: int
    released: bool = False


class _StagedRingBatch(msgspec.Struct, frozen=True):
    keys: List[str]
    ptrs: List[int]
    sizes: List[int]
    lease: Optional[_RingLease]
    cuda_event: Any = None


class EncoderGpuStagingRing:
    """Pre-registered contiguous send ring for single-tier Mooncake encoders.

    Allocates a fixed (default 2 GiB) circular staging buffer permanently registered
    with ``embedding_store``. On ``protocol == "rdma"`` the ring lives in CUDA HBM
    for zero-host-bounce GPUDirect RDMA PUTs; on non-RDMA protocols (e.g. ``tcp``)
    the ring automatically falls back to pinned CPU memory so CPU memcpy / TCP
    transports never dereference CUDA device pointers.

    Hard safety invariants:
    - Full-ring bursts block via condition-variable backpressure waiting for the
      oldest in-flight PUT to finish; they never fall back to dynamic
      ``register_buffer`` calls on temporary tensors.
    - ``close()`` drains active PUTs, calls ``embedding_store.unregister_buffer``,
      and releases ``self.ring_tensor``. Store segment unmount and store close are
      owned by ``MMEncoder.close()``.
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

        store_proto = (
            str(getattr(getattr(embedding_store, "config", None), "protocol", "") or "")
            .strip()
            .lower()
        )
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

        self.ring_size_bytes = _align_up(max(RING_SLICE_ALIGN_BYTES, resolved_bytes))
        if self.device.type == "cpu":
            self.ring_tensor: Optional[torch.Tensor] = torch.empty(
                (self.ring_size_bytes,),
                dtype=torch.uint8,
                device=self.device,
                pin_memory=pin_cpu,
            )
        else:
            self.ring_tensor = torch.empty(
                (self.ring_size_bytes,),
                dtype=torch.uint8,
                device=self.device,
            )
        self._base_ptr = int(self.ring_tensor.data_ptr())
        self._registered = False
        if self.embedding_store is not None and self.ring_size_bytes > 0:
            self.embedding_store.register_buffer(self.ring_tensor)
            self._registered = True

        self._cond = threading.Condition()
        self._head_vpos = 0
        self._tail_vpos = 0
        self._leases: Deque[_RingLease] = deque()
        self._active_puts = 0
        self._closed = False
        self.stats = {
            "staged_batches": 0,
            "staged_items": 0,
            "staged_bytes": 0,
            "backpressure_waits": 0,
            "wrap_arounds": 0,
        }
        logger.info(
            "EncoderGpuStagingRing initialized on %s (pinned=%s, protocol=%s): %.2f MiB (registered=%s).",
            self.device,
            pin_cpu,
            store_proto or "default",
            self.ring_size_bytes / (1024**2),
            self._registered,
        )

    def _plan_allocation_locked(
        self, tail_vpos: int, sizes: List[int]
    ) -> tuple[int, List[int], int]:
        """Compute physical offsets and virtual end position for a batch of slice sizes."""
        cap = self.ring_size_bytes
        cur_v = tail_vpos
        phys_offsets: List[int] = []
        wraps = 0
        for raw_sz in sizes:
            aligned_sz = _align_up(raw_sz)
            if aligned_sz > cap:
                raise ValueError(
                    f"Single embedding slice ({raw_sz} B, aligned {aligned_sz} B) exceeds "
                    f"EncoderGpuStagingRing capacity ({cap} B)"
                )
            phys = cur_v % cap
            if phys + aligned_sz > cap:
                cur_v += cap - phys
                phys = 0
                wraps += 1
            phys_offsets.append(phys)
            cur_v += aligned_sz
        if cur_v - tail_vpos > cap:
            raise ValueError(
                f"Micro-batch total aligned staging footprint ({cur_v - tail_vpos} B) exceeds "
                f"EncoderGpuStagingRing capacity ({cap} B); increase MOONCAKE_GPU_STAGING_RING_MB "
                f"or lower SGLANG_ENCODER_VIT_MAX_BATCH_TOKENS"
            )
        return cur_v, phys_offsets, wraps

    def _release_lease(self, lease: Optional[_RingLease]) -> None:
        if lease is None:
            return
        with self._cond:
            lease.released = True
            while self._leases and self._leases[0].released:
                done = self._leases.popleft()
                self._head_vpos = done.vend
            self._cond.notify_all()

    def stage_and_prepare_put(
        self,
        keys: List[str],
        tensors: List[torch.Tensor],
        *,
        producer_stream: Optional[torch.cuda.Stream] = None,
    ) -> _StagedRingBatch:
        """Copy ViT output slices into pre-registered ring slots and record a CUDA event."""
        if len(keys) != len(tensors):
            raise ValueError(
                f"keys/tensors length mismatch: {len(keys)} vs {len(tensors)}"
            )
        if not keys:
            return _StagedRingBatch(
                keys=[], ptrs=[], sizes=[], lease=None, cuda_event=None
            )

        normalized: List[torch.Tensor] = []
        byte_sizes: List[int] = []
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
            normalized.append(src)
            byte_sizes.append(nbytes)

        with self._cond:
            while True:
                if self._closed or self.ring_tensor is None:
                    raise RuntimeError("EncoderGpuStagingRing is closed")
                vend, phys_offsets, wraps = self._plan_allocation_locked(
                    self._tail_vpos, byte_sizes
                )
                if vend - self._head_vpos <= self.ring_size_bytes:
                    lease = _RingLease(
                        vstart=self._tail_vpos, vend=vend, released=False
                    )
                    self._leases.append(lease)
                    self._tail_vpos = vend
                    self._active_puts += 1
                    self.stats["staged_batches"] += 1
                    self.stats["staged_items"] += len(keys)
                    self.stats["staged_bytes"] += sum(byte_sizes)
                    self.stats["wrap_arounds"] += wraps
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
                    if producer_stream is not None and producer_stream != ring_stream:
                        ring_stream.wait_stream(producer_stream)
                    src_streams = [
                        torch.cuda.current_stream(src.device) if src.is_cuda else None
                        for src in normalized
                    ]
                    with torch.cuda.stream(ring_stream):
                        for src, src_stream, phys_off, nbytes in zip(
                            normalized, src_streams, phys_offsets, byte_sizes
                        ):
                            if src.is_cuda:
                                if src_stream is not None and src_stream != ring_stream:
                                    ring_stream.wait_stream(src_stream)
                                    src.record_stream(ring_stream)
                                elif (
                                    producer_stream is not None
                                    and producer_stream != ring_stream
                                ):
                                    src.record_stream(ring_stream)
                            dst_bytes = ring_buf[phys_off : phys_off + nbytes]
                            dst_view = dst_bytes.view(self.dtype).reshape(src.shape)
                            dst_view.copy_(src, non_blocking=True)
                            ptrs.append(self._base_ptr + phys_off)
                        cuda_event = torch.cuda.Event()
                        cuda_event.record(ring_stream)
            else:
                cuda_src_dev = next((s.device for s in normalized if s.is_cuda), None)
                if cuda_src_dev is not None:
                    use_non_blocking = ring_buf.is_pinned()
                    with torch.cuda.device(cuda_src_dev):
                        copy_stream = torch.cuda.current_stream(cuda_src_dev)
                        if (
                            producer_stream is not None
                            and producer_stream != copy_stream
                        ):
                            copy_stream.wait_stream(producer_stream)
                        with torch.cuda.stream(copy_stream):
                            for src, phys_off, nbytes in zip(
                                normalized, phys_offsets, byte_sizes
                            ):
                                if src.is_cuda and use_non_blocking:
                                    src.record_stream(copy_stream)
                                dst_bytes = ring_buf[phys_off : phys_off + nbytes]
                                dst_view = dst_bytes.view(self.dtype).reshape(src.shape)
                                dst_view.copy_(src, non_blocking=use_non_blocking)
                                ptrs.append(self._base_ptr + phys_off)
                            cuda_event = torch.cuda.Event()
                            cuda_event.record(copy_stream)
                else:
                    for src, phys_off, nbytes in zip(
                        normalized, phys_offsets, byte_sizes
                    ):
                        dst_bytes = ring_buf[phys_off : phys_off + nbytes]
                        dst_view = dst_bytes.view(self.dtype).reshape(src.shape)
                        dst_view.copy_(src, non_blocking=False)
                        ptrs.append(self._base_ptr + phys_off)
        except BaseException:
            with self._cond:
                self._active_puts = max(0, self._active_puts - 1)
            self._release_lease(lease)
            raise

        return _StagedRingBatch(
            keys=list(keys),
            ptrs=ptrs,
            sizes=byte_sizes,
            lease=lease,
            cuda_event=cuda_event,
        )

    def finish_staged_put(
        self,
        staged: _StagedRingBatch,
        *,
        skip_exist_check: bool = True,
    ) -> bool:
        """Wait for staging CUDA event, write once to Mooncake Store, and free ring slots."""
        if not staged.keys:
            if staged.lease is not None:
                with self._cond:
                    self._active_puts = max(0, self._active_puts - 1)
                self._release_lease(staged.lease)
            return True

        put_ok = True
        try:
            if staged.cuda_event is not None:
                staged.cuda_event.synchronize()
            store = self.embedding_store
            if store is None:
                put_ok = False
            else:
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
            with self._cond:
                self._active_puts = max(0, self._active_puts - 1)
            self._release_lease(staged.lease)
        return put_ok

    def close(self) -> None:
        """Drain active PUTs, unregister the staging ring MR, and release ring memory."""
        with self._cond:
            if self._closed and self.ring_tensor is None:
                return
            self._closed = True
            self._cond.notify_all()
            while self._active_puts > 0:
                if not self._cond.wait(timeout=5.0):
                    logger.warning(
                        "Timed out waiting for %d active staging PUT(s) during close()",
                        self._active_puts,
                    )
                    break

        store = self.embedding_store
        if self._registered and self.ring_tensor is not None and store is not None:
            try:
                store.unregister_buffer(self.ring_tensor)
            except Exception:
                logger.warning(
                    "Failed to unregister staging ring buffer during close()",
                    exc_info=True,
                )
            finally:
                self._registered = False

        self.ring_tensor = None
