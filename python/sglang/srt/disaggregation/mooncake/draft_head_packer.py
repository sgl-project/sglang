"""Packs one decode rank's draft KV heads into registered GPU staging, page by page.

Draft KV is [slot, head, head_dim]: with fewer heads per decode rank, the bytes a
decode rank needs are strided per token. Packing them on the prefill GPU turns one
RDMA write per token into one per page.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, List, Tuple

import msgspec
import numpy as np
import numpy.typing as npt
import torch

# Arbitrary; bounds the staging memory, not the request length.
_MAX_PAGES_PER_BATCH = 256
_NUM_BUFFERS = 4

logger = logging.getLogger(__name__)


class DraftEntryJob(msgspec.Struct, frozen=True):
    entry: int  # index into the draft tensor list
    dst_base_ptr: int
    head_start: int
    num_heads: int


class _StagingBuffer:
    def __init__(self, *, nbytes: int, device: torch.device):
        self.data = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.stream = torch.cuda.Stream(device=device)


# Mooncake may retry a timed-out batch after the caller has lost its handle
# (ADR #44186). Keep these allocations registered and out of the allocator
# even across manager teardown. Only process exit can retire them safely.
_QUARANTINED: list[_StagingBuffer] = []


class DraftHeadPacker:
    def __init__(
        self,
        *,
        tensors: List[torch.Tensor],
        page_size: int,
        window_pages: int,
        register: Callable[[List[int], List[int]], None],
        deregister: Callable[[List[int]], int] | None = None,
    ):
        self._tensors = tensors
        self._page_size = page_size
        self._device = tensors[0].device
        # A windowed draft sends at most window_pages per request, so a larger
        # staging buffer would sit unused; 0 means every page is sent.
        self._pages_per_batch = (
            min(window_pages, _MAX_PAGES_PER_BATCH)
            if window_pages > 0
            else _MAX_PAGES_PER_BATCH
        )
        # Sized for a decode rank that keeps every local head, the upper bound.
        self._batch_bytes = self._pages_per_batch * sum(
            t[0].nbytes * page_size for t in tensors
        )
        self._condition = threading.Condition()
        self._closed = False
        self._failed_ptrs = set()
        self._deregister = deregister
        buffers = [
            _StagingBuffer(nbytes=self._batch_bytes, device=self._device)
            for _ in range(_NUM_BUFFERS)
        ]
        # The engine raises when it rejects a region; there is no status to check.
        self._ptrs = [b.data.data_ptr() for b in buffers]
        register(self._ptrs, [self._batch_bytes] * len(buffers))
        self._free = buffers

    def close(self, timeout: float = 3.0) -> None:
        """Deregister idle MRs only, bounded by the manager's worker join budget."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            drained = self._condition.wait_for(
                lambda: (
                    self._deregister is None
                    or len(self._free) + len(self._failed_ptrs) == _NUM_BUFFERS
                ),
                timeout=timeout,
            )
            if self._deregister is None:
                return
            # The timeout is only a teardown budget. A late sender owns its
            # buffer until it returns and then quarantines it below.
            if not drained:
                logger.error("Draft sends remain active, retaining their staging MRs")
            idle = {b.data.data_ptr() for b in self._free}
            ptrs = [p for p in self._ptrs if p in idle]
            try:
                if ptrs and self._deregister(ptrs) not in (None, 0):
                    raise RuntimeError("Mooncake draft staging deregistration failed")
            except Exception:
                # A partially successful batch may leave some MRs live.
                _QUARANTINED.extend(self._free)
                raise
            finally:
                self._deregister = None
                self._free.clear()
                self._condition.notify_all()

    def send(
        self,
        *,
        src_page_indices: npt.NDArray,
        dst_page_indices: npt.NDArray,
        jobs: List[DraftEntryJob],
        transfer: Callable[[List[int], List[int], List[int]], int],
        contiguous_slot: bool = False,
    ) -> int:
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._closed or self._free or len(self._failed_ptrs) == _NUM_BUFFERS
                )
            )
            if self._closed:
                return -1
            if not self._free:
                logger.error("All Mooncake draft ring staging buffers are quarantined")
                return -1
            buffer = self._free.pop()
        unsettled_ring_write = False
        try:
            if contiguous_slot:
                self._validate_slot(src_page_indices, dst_page_indices, jobs)
            for start in range(0, len(src_page_indices), self._pages_per_batch):
                end = start + self._pages_per_batch
                src, dst, lengths = self._pack(
                    buffer=buffer,
                    src_pages=src_page_indices[start:end],
                    dst_pages=dst_page_indices[start:end],
                    jobs=jobs,
                    contiguous_slot=contiguous_slot,
                )
                unsettled_ring_write = contiguous_slot
                ret = transfer(src, dst, lengths)
                if ret != 0:
                    return ret
                unsettled_ring_write = False
            return 0
        except torch.OutOfMemoryError as e:
            # Runs on the transfer executor: a raise would stop the transfer
            # worker, so fail only this request.
            logger.error(f"packing draft KV heads ran out of GPU memory: {e}")
            return -1
        finally:
            with self._condition:
                if unsettled_ring_write or (self._closed and self._deregister is None):
                    self._failed_ptrs.add(buffer.data.data_ptr())
                    _QUARANTINED.append(buffer)
                    logger.error(
                        "Mooncake draft write failed or outlived teardown, quarantining staging allocation "
                        "for process lifetime (%d/%d retired)",
                        len(self._failed_ptrs),
                        _NUM_BUFFERS,
                    )
                else:
                    self._free.append(buffer)
                self._condition.notify_all()

    def _validate_slot(self, src_pages, dst_pages, jobs):
        # Only the M3.1 ring uses contiguous_slot. Its physical page order is
        # validated independently of the generic arbitrary-page gather below.
        if len(src_pages) != len(dst_pages) or len(jobs) != len(self._tensors):
            raise ValueError("Mismatched draft ring pages or entries")
        for pages in (src_pages, dst_pages):
            if (
                pages.ndim != 1
                or len(pages) == 0
                or int(pages[0]) < 1
                or not np.issubdtype(pages.dtype, np.integer)
                or not np.all(np.diff(pages) == 1)
            ):
                raise ValueError("Expected contiguous physical draft ring pages")
        end = (int(src_pages[-1]) + 1) * self._page_size
        for i, (job, tensor) in enumerate(zip(jobs, self._tensors)):
            if (
                job.entry != i
                or tensor.ndim != 3
                or not tensor.is_contiguous()
                or tensor.device != self._device
                or end > tensor.shape[0]
                or job.head_start < 0
                or job.num_heads <= 0
                or job.head_start + job.num_heads > tensor.shape[1]
            ):
                raise ValueError("Expected valid NHD draft ring head slice")

    def _pack(
        self,
        *,
        buffer: _StagingBuffer,
        src_pages: npt.NDArray,
        dst_pages: npt.NDArray,
        jobs: List[DraftEntryJob],
        contiguous_slot: bool = False,
    ) -> Tuple[List[int], List[int], List[int]]:
        num_pages = len(src_pages)
        src, dst, lengths = [], [], []
        offset = 0
        with torch.cuda.device(self._device), torch.cuda.stream(buffer.stream):
            if not contiguous_slot:
                pages = torch.from_numpy(src_pages.astype(np.int64)).to(
                    self._device, non_blocking=True
                )
            for job in jobs:
                tensor = self._tensors[job.entry]
                whole_pages = tensor.shape[0] // self._page_size * self._page_size
                # [slot, head, head_dim] -> [page, token, head, head bytes]
                paged = (
                    tensor[:whole_pages]
                    .view(torch.uint8)
                    .view(-1, self._page_size, tensor.shape[1], tensor[0, 0].nbytes)
                )
                heads = paged[:, :, job.head_start : job.head_start + job.num_heads]
                # A whole ring is already page ordered. Copy its selected heads
                # directly to registered memory without a per-plane gather.
                if contiguous_slot:
                    picked = heads.narrow(0, int(src_pages[0]), num_pages)
                else:
                    picked = heads.index_select(0, pages)
                page_bytes = picked[0].numel()
                out = buffer.data[offset : offset + num_pages * page_bytes]
                out.view(picked.shape).copy_(picked)
                base = buffer.data.data_ptr() + offset
                if contiguous_slot:
                    # A validated ring slot is one contiguous span on both
                    # sides after packing. One RDMA write per K/V buffer.
                    src.append(base)
                    dst.append(job.dst_base_ptr + int(dst_pages[0]) * page_bytes)
                    lengths.append(num_pages * page_bytes)
                else:
                    src.extend(base + np.arange(num_pages, dtype=np.int64) * page_bytes)
                    dst.extend(
                        job.dst_base_ptr + dst_pages.astype(np.int64) * page_bytes
                    )
                    lengths.extend([page_bytes] * num_pages)
                offset += num_pages * page_bytes
            buffer.stream.synchronize()
        return [int(x) for x in src], [int(x) for x in dst], lengths
