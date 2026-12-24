"""Packs one decode rank's heads of NVFP4 page rows into registered GPU memory.

A decode rank with fewer KV heads reads several short cuts from each prefill page
row, but they fill its own row without gaps. Sending each cut separately costs one
RDMA write per cut, and at that size a NIC runs out of messages before bandwidth.
Packing on the prefill GPU leaves one write per run of consecutive decode pages.
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import torch

from sglang.srt.disaggregation.common.head_slice_layout import HeadSliceSegment
from sglang.srt.disaggregation.mooncake.registered_buffers import (
    RegisteredBuffer,
    RegisteredBufferPool,
)

# Bounds the staging memory, not the request: a longer send takes several batches.
_BUFFER_BYTES = 64 << 20
_WORD = torch.int64
_WORD_BYTES = 8


class PageRowPacker(RegisteredBufferPool):
    def __init__(
        self,
        *,
        slab: torch.Tensor,
        count: int,
        register: Callable[[List[int], List[int]], None],
        deregister: Callable[[List[int]], int] | None = None,
        buffer_bytes: int = _BUFFER_BYTES,
    ):
        """``slab`` is the uint8 ``[layer, page, row bytes]`` KV pool; ``count`` is
        the number of threads that may send at once."""
        super().__init__(
            count=count,
            nbytes=buffer_bytes,
            device=slab.device,
            register=register,
            deregister=deregister,
        )
        self._slab = slab.view(_WORD)
        self._layer_ptrs = [layer.data_ptr() for layer in slab]
        self._row_bytes = slab.shape[2]
        self._buffer_bytes = buffer_bytes

    def accepts(self, jobs: Sequence[dict]) -> bool:
        """Whether the jobs cover every layer and fill whole decode rows."""
        if [job["src_base_ptr"] for job in jobs] != self._layer_ptrs:
            return False
        first = jobs[0]
        cuts: List[HeadSliceSegment] = first["segments"]
        row_bytes = first["dst_page_bytes"]
        end = 0
        for cut in sorted(cuts, key=lambda c: c.dst_offset):
            if cut.dst_offset != end or cut.src_offset % _WORD_BYTES:
                return False
            if cut.num_bytes % _WORD_BYTES:
                return False
            end += cut.num_bytes
        return (
            end == row_bytes
            and first["src_page_bytes"] == self._row_bytes
            and len(jobs) * row_bytes <= self._buffer_bytes
            and all(
                job["segments"] == cuts and job["dst_page_bytes"] == row_bytes
                for job in jobs
            )
        )

    def send(
        self,
        *,
        jobs: Sequence[dict],
        src_page_indices: npt.NDArray,
        dst_page_indices: npt.NDArray,
        write: Callable[[np.ndarray, np.ndarray, np.ndarray], int],
    ) -> int | None:
        """Send the pages of every layer; the status of the first failed write, or
        None, with nothing sent, when no buffer is left."""
        buffer = self._acquire()
        if buffer is None:
            return None
        unsettled = False
        try:
            # Packing takes pages in any order, so take the one that leaves the
            # fewest runs at the destination.
            order = np.argsort(dst_page_indices, kind="stable")
            src_pages = src_page_indices[order].astype(np.int64)
            dst_pages = dst_page_indices[order].astype(np.int64)
            row_bytes = jobs[0]["dst_page_bytes"]
            step = self._buffer_bytes // (len(jobs) * row_bytes)
            for start in range(0, len(src_pages), step):
                self._pack(buffer, src_pages[start : start + step], jobs[0])
                writes = self._plan(
                    buffer.data.data_ptr(), dst_pages[start : start + step], jobs
                )
                unsettled = True
                ret = write(*writes)
                if ret != 0:
                    return ret
                unsettled = False
            return 0
        finally:
            self._release(buffer, unsettled=unsettled)

    def _pack(self, buffer: RegisteredBuffer, pages: npt.NDArray, job: dict) -> None:
        """Layer-major ``[layer, page, decode row]``, as in the decode pool."""
        shape = (len(self._layer_ptrs), len(pages), job["dst_page_bytes"])
        with torch.cuda.device(self._slab.device), torch.cuda.stream(buffer.stream):
            index = torch.from_numpy(pages).to(self._slab.device, non_blocking=True)
            packed = buffer.data[: np.prod(shape)].view(_WORD).view(*shape[:2], -1)
            for cut in job["segments"]:
                words = cut.num_bytes // _WORD_BYTES
                rows = self._slab.narrow(2, cut.src_offset // _WORD_BYTES, words)
                packed.narrow(2, cut.dst_offset // _WORD_BYTES, words).copy_(
                    rows.index_select(1, index)
                )
            buffer.stream.synchronize()

    @staticmethod
    def _plan(
        src_ptr: int, dst_pages: npt.NDArray, jobs: Sequence[dict]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """uint64 addresses and lengths, one write per layer and run of pages."""
        row_bytes = np.uint64(jobs[0]["dst_page_bytes"])
        starts = np.append(0, np.flatnonzero(np.diff(dst_pages) != 1) + 1)
        lengths = np.diff(np.append(starts, len(dst_pages))).astype(np.uint64)
        layers = np.arange(len(jobs), dtype=np.uint64)[:, None]
        src_pages = layers * np.uint64(len(dst_pages)) + starts.astype(np.uint64)
        dst_ptrs = np.array([job["dst_base_ptr"] for job in jobs], dtype=np.uint64)
        return (
            (np.uint64(src_ptr) + src_pages * row_bytes).ravel(),
            (
                dst_ptrs[:, None] + dst_pages[starts].astype(np.uint64) * row_bytes
            ).ravel(),
            np.tile(lengths * row_bytes, len(jobs)),
        )
