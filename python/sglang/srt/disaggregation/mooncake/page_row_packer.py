"""Packs one decode rank's NVFP4 page rows into registered GPU memory.

A decode rank with fewer KV heads reads several short cuts from each prefill page
row, but they fill its own row without gaps. Sending each cut separately costs one
RDMA write per cut, and at that size a NIC runs out of messages before bandwidth.
Packing on the prefill GPU leaves one write per run of consecutive decode pages.
Index rows have the KV's page ids and are the same on every decode rank, so they
take the same route as rows of a single cut.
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
        slabs: Sequence[torch.Tensor],
        count: int,
        register: Callable[[List[int], List[int]], None],
        deregister: Callable[[List[int]], int] | None = None,
        buffer_bytes: int = _BUFFER_BYTES,
    ):
        """``slabs`` are uint8 ``[layer, page, row bytes]`` pools with the same page
        ids; ``count`` is the number of threads that may send at once."""
        super().__init__(
            count=count,
            nbytes=buffer_bytes,
            device=slabs[0].device,
            register=register,
            deregister=deregister,
        )
        self._slabs = [slab.view(_WORD) for slab in slabs]
        self._layer_ptrs = [[layer.data_ptr() for layer in slab] for slab in slabs]
        self._row_bytes = [slab.shape[2] for slab in slabs]
        self._buffer_bytes = buffer_bytes

    def accepts(self, groups: Sequence[Sequence[dict]]) -> bool:
        """Whether each group covers every layer of its slab in whole decode rows."""
        return (
            len(groups) <= len(self._slabs)
            and all(
                self._covers(jobs, *slab)
                for jobs, *slab in zip(groups, self._layer_ptrs, self._row_bytes)
            )
            and _page_bytes(groups) <= self._buffer_bytes
        )

    @staticmethod
    def _covers(jobs: Sequence[dict], layer_ptrs: List[int], row_bytes: int) -> bool:
        if [job["src_base_ptr"] for job in jobs] != layer_ptrs:
            return False
        cuts: List[HeadSliceSegment] = jobs[0]["segments"]
        dst_row_bytes = jobs[0]["dst_page_bytes"]
        end = 0
        for cut in sorted(cuts, key=lambda c: c.dst_offset):
            if cut.dst_offset != end or cut.src_offset % _WORD_BYTES:
                return False
            if cut.num_bytes % _WORD_BYTES:
                return False
            end += cut.num_bytes
        return end == dst_row_bytes and all(
            job["segments"] == cuts
            and job["src_page_bytes"] == row_bytes
            and job["dst_page_bytes"] == dst_row_bytes
            for job in jobs
        )

    def send(
        self,
        *,
        groups: Sequence[Sequence[dict]],
        src_page_indices: npt.NDArray,
        dst_page_indices: npt.NDArray,
        write: Callable[[np.ndarray, np.ndarray, np.ndarray], int],
    ) -> int | None:
        """Send the pages of every layer, ``groups[i]`` from slab ``i``; the status
        of the first failed write, or None, with nothing sent, when no buffer is left.
        """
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
            step = self._buffer_bytes // _page_bytes(groups)
            for start in range(0, len(src_pages), step):
                self._pack(buffer, src_pages[start : start + step], groups)
                writes = self._plan(
                    buffer.data.data_ptr(), dst_pages[start : start + step], groups
                )
                unsettled = True
                ret = write(*writes)
                if ret != 0:
                    return ret
                unsettled = False
            return 0
        finally:
            self._release(buffer, unsettled=unsettled)

    def _pack(
        self,
        buffer: RegisteredBuffer,
        pages: npt.NDArray,
        groups: Sequence[Sequence[dict]],
    ) -> None:
        """One layer-major ``[layer, page, decode row]`` block per group."""
        device = self._slabs[0].device
        with torch.cuda.device(device), torch.cuda.stream(buffer.stream):
            index = torch.from_numpy(pages).to(device, non_blocking=True)
            words = buffer.data.view(_WORD)
            for slab, jobs in zip(self._slabs, groups):
                shape = (
                    len(jobs),
                    len(pages),
                    jobs[0]["dst_page_bytes"] // _WORD_BYTES,
                )
                size = shape[0] * shape[1] * shape[2]
                packed, words = words[:size].view(shape), words[size:]
                for cut in jobs[0]["segments"]:
                    width = cut.num_bytes // _WORD_BYTES
                    rows = slab.narrow(2, cut.src_offset // _WORD_BYTES, width)
                    packed.narrow(2, cut.dst_offset // _WORD_BYTES, width).copy_(
                        rows.index_select(1, index)
                    )
            buffer.stream.synchronize()

    @staticmethod
    def _plan(
        src_ptr: int, dst_pages: npt.NDArray, groups: Sequence[Sequence[dict]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """uint64 addresses and lengths, one write per layer and run of pages."""
        starts = np.append(0, np.flatnonzero(np.diff(dst_pages) != 1) + 1)
        lengths = np.diff(np.append(starts, len(dst_pages))).astype(np.uint64)
        plans = []
        for jobs in groups:
            row_bytes = np.uint64(jobs[0]["dst_page_bytes"])
            layers = np.arange(len(jobs), dtype=np.uint64)[:, None]
            src_pages = layers * np.uint64(len(dst_pages)) + starts.astype(np.uint64)
            dst_ptrs = np.array([job["dst_base_ptr"] for job in jobs], dtype=np.uint64)
            dst_offsets = dst_pages[starts].astype(np.uint64) * row_bytes
            plans.append(
                (
                    (np.uint64(src_ptr) + src_pages * row_bytes).ravel(),
                    (dst_ptrs[:, None] + dst_offsets).ravel(),
                    np.tile(lengths * row_bytes, len(jobs)),
                )
            )
            src_ptr += len(jobs) * len(dst_pages) * int(row_bytes)
        src, dst, size = zip(*plans)
        return np.concatenate(src), np.concatenate(dst), np.concatenate(size)


def _page_bytes(groups: Sequence[Sequence[dict]]) -> int:
    """What one page takes in the buffer, over every layer of every group."""
    return sum(len(jobs) * jobs[0]["dst_page_bytes"] for jobs in groups)
