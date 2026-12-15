"""One pinned host buffer for the KV cache, copied around a pause.

torch_memory_saver pins a host backup per allocation, and pinning memory runs
at about 2 GB/s. A KV cache is made of many small per-layer buffers (128 of
40 MiB for a 64-layer model), so pausing it spends far longer pinning than
copying: 2.6 s for 5 GB, of which the copies are 0.15 s.

Copying the cache into one buffer that is pinned once turns the pause into a
PCIe transfer, and the buffer stays pinned for the next pause.
"""

import logging
import time
from typing import Any, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# The pool reports its size as a float in GiB, so the two sides of the check
# below may differ by that rounding and nothing else. A whole page missing is
# far larger than this; a buffer of a few kilobytes is smaller, which is why
# the pool has to name those itself rather than rely on this check.
ACCOUNTING_SLACK_RATIO = 1e-4


def kv_cache_host_backup_tensors(pool: Any) -> List[torch.Tensor]:
    """The device tensors that hold ``pool``'s cache, or [] when they are unknown.

    The pool names its own buffers, so a variant that adds one has to say so
    where it is defined. A pool that names none is never backed up: the caller
    then flushes the prefix cache instead of restoring an incomplete copy.
    """
    try:
        tensors = pool.kv_backup_tensors()
    except (AttributeError, NotImplementedError):
        return []

    # Two views of one allocation are two ranges, not two copies; the same
    # tensor listed twice is.
    unique = {}
    for tensor in tensors:
        if torch.is_tensor(tensor):
            unique[(tensor.data_ptr(), tensor.nbytes)] = tensor
    return list(unique.values())


class KVCacheHostBackup:
    """Copies a KV cache into one pinned host buffer and back."""

    def __init__(self, num_streams: int = 4):
        self._num_streams = num_streams
        self._streams: List[Any] = []
        self._buffer: Optional[torch.Tensor] = None
        # (host view, device tensor) pairs, rebuilt on every save because a
        # pool may be reallocated after a CUDA graph capture.
        self._slices: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._prepared: List[Tuple[torch.Tensor, torch.Tensor]] = []
        # None until the ranks have measured which order copies faster; every
        # rank holds the same verdict because it comes from a gather.
        self.serial_copy: Optional[bool] = None

    def pinned_bytes(self) -> int:
        """Host bytes the buffer already holds; 0 before the first pause."""
        return 0 if self._buffer is None else self._buffer.numel()

    def reserve(self, pool: Any) -> bool:
        """Pin the buffer for ``pool`` without copying into it.

        Every rank may call this at once: pinning is host work. The copies in
        ``save`` are what the ranks may have to take turns at.
        """
        # A pool that cannot be prepared leaves nothing for probe() to copy.
        self._prepared = []
        self._prepared = self._prepare(pool) or []
        return bool(self._prepared)

    def save(self, pool: Any) -> bool:
        """Copy the cache into the pinned buffer; False leaves it unbacked."""
        # A failed save must not leave an earlier copy, or a partial one, to be
        # restored instead: a partial copy would put garbage in the cache.
        self._slices = []
        # The probe is over, and its views would keep the old buffer alive
        # through the reallocation a reshaped pool needs below.
        self._prepared = []
        start = time.perf_counter()
        try:
            slices = self._prepare(pool)
            if slices is not None:
                self._copy(slices)
        except RuntimeError as error:
            # The pool named a buffer this cannot copy, e.g. one that is not
            # contiguous. Reaching the caller's barriers matters more than the
            # pause being short.
            logger.warning(
                "Copying the KV cache into its backup failed (%s); the prefix "
                "cache is flushed instead.",
                error,
            )
            return False
        if slices is None:
            return False
        self._slices = slices
        logger.info(
            "Backed up %.1f GiB of KV cache into pinned host memory in %.2f s.",
            self._buffer.numel() / 1024**3,
            time.perf_counter() - start,
        )
        return True

    def _prepare(self, pool: Any) -> Optional[List[Tuple[torch.Tensor, torch.Tensor]]]:
        tensors = kv_cache_host_backup_tensors(pool)
        total = sum(tensor.nbytes for tensor in tensors)
        if total == 0:
            logger.warning(
                "The KV cache pool %s names no buffer to back up; the prefix "
                "cache is flushed instead of being restored.",
                type(pool).__name__,
            )
            return None
        # Nothing else backs this tag up, so an allocation the list above does
        # not reach would be unmapped without a copy. Check the list against the
        # pool's own accounting before trusting it.
        accounted = float(getattr(pool, "mem_usage", 0) or 0) * 1024**3
        # Both sides count the same shapes, so only float rounding in the GiB
        # figure may separate them: anything larger is a buffer the pool did
        # not name, which the pause would release without a copy.
        slack = accounted * ACCOUNTING_SLACK_RATIO
        if accounted and accounted - total > slack:
            logger.warning(
                "The KV cache backup covers %.2f GiB of the %.2f GiB the pool "
                "reports, so this pool has buffers it does not know; the prefix "
                "cache is flushed instead of being restored.",
                total / 1024**3,
                accounted / 1024**3,
            )
            return None
        # A view of the buffer needs its dtype's alignment, and the buffer
        # before it may end anywhere (an fp8 scale next to a bf16 tensor, say),
        # so every offset is rounded up and the buffer is sized by that.
        layout = []
        offset = 0
        for tensor in tensors:
            offset += -offset % max(1, tensor.element_size())
            layout.append((offset, tensor))
            offset += tensor.nbytes
        if self._buffer is None or self._buffer.numel() != offset:
            # Pinned once. Pinning runs at ~2 GB/s, so a 5 GB cache pays about
            # 2.5 s here and never again. A pool that changed shape frees the
            # old buffer first: the host never holds both pinned at once.
            self._buffer = None
            self._buffer = torch.empty(offset, dtype=torch.uint8, pin_memory=True)
        slices = []
        for offset, tensor in layout:
            host = (
                self._buffer[offset : offset + tensor.nbytes]
                .view(tensor.dtype)
                .view(tensor.shape)
            )
            slices.append((host, tensor))
        return slices

    def probe(self, bytes_to_copy: int = 64 * 1024 * 1024) -> bool:
        """Copy a small part of the cache, for timing the ranks together.

        Nothing is read back: the buffer is overwritten by the next ``save``.
        False means there was nothing to time: the caller copies together this
        time and measures again at the next release.
        """
        try:
            for host, device in self._prepared:
                if bytes_to_copy <= 0:
                    break
                elements = min(host.numel(), bytes_to_copy // host.element_size())
                if elements:
                    host.view(-1)[:elements].copy_(
                        device.view(-1)[:elements], non_blocking=True
                    )
                    bytes_to_copy -= elements * host.element_size()
            if self._prepared:
                torch.get_device_module().synchronize()
        except RuntimeError as error:
            logger.warning("Timing the KV cache copy failed (%s).", error)
            return False
        return bool(self._prepared)

    def release(self) -> None:
        """Free the pinned buffer; the next pause pins it again, at ~2 GB/s."""
        self._slices = []
        self._prepared = []
        self._buffer = None

    def discard(self) -> None:
        """Forget the saved copy; a later resume leaves the cache unbacked."""
        self._slices = []
        self._prepared = []

    def restore(self) -> None:
        """Copy the saved cache back into the remapped device tensors."""
        # Nothing refers to the pool once the copy is spent, with or without
        # one to make: a later resume must not repeat it into tensors the pool
        # may have reallocated since.
        self._prepared = []
        if self._slices:
            slices, self._slices = self._slices, []
            self._copy([(device, host) for host, device in slices])

    def _copy(self, pairs: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        streams = self._get_streams()
        for index, (destination, source) in enumerate(pairs):
            if streams:
                with torch.cuda.stream(streams[index % len(streams)]):
                    destination.copy_(source, non_blocking=True)
            else:
                destination.copy_(source)
        for stream in streams:
            stream.synchronize()

    def _get_streams(self) -> List[Any]:
        if not self._streams and torch.cuda.is_available():
            self._streams = [torch.cuda.Stream() for _ in range(self._num_streams)]
        return self._streams
