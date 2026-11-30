"""Destination runs of the page_first staged HiCache write-back.

The host side of ``staged_write_back.cuh`` moves staged pages to host memory.
Destination pages that are adjacent in host memory may leave as one copy, but
one copy must stay inside one pinned host range (one ``cudaHostRegister`` call
or one ``cudaHostAlloc`` allocation), and pageable memory has no range at all.
Every case compares the whole destination with a page-by-page copy, including
the pages that must keep their sentinel.
"""

import mmap
import unittest

import torch

from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_pf,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")

LAYERS = 2
DIM = 576  # one MLA token row: 1152 bytes of bf16
HOST_PAGES = 8
# Tokens per page. 16 -> 36,864-byte pages, copied with cudaMemcpyAsync;
# 64 -> 147,456-byte pages, at or above the 128 KiB cudaMemcpyBatchAsync threshold.
PAGE_TOKENS = (16, 64)
SENTINEL = 0x7F7F


class _HostPages:
    """Page-aligned anonymous host memory; ``ranges`` are pinned one call each."""

    def __init__(self, page_bytes: int, ranges):
        self.buffer = mmap.mmap(-1, HOST_PAGES * page_bytes)
        self.flat = torch.frombuffer(self.buffer, dtype=torch.int16)
        self.flat.fill_(SENTINEL)
        self.pinned = []
        for first, last in ranges:
            address = self.flat.data_ptr() + first * page_bytes
            error = torch.cuda.cudart().cudaHostRegister(
                address, (last - first) * page_bytes, 0
            )
            if int(error) != 0:
                raise RuntimeError(f"cudaHostRegister failed: {error}")
            self.pinned.append(address)

    def release(self) -> None:
        for address in self.pinned:
            torch.cuda.cudart().cudaHostUnregister(address)
        self.pinned = []


@unittest.skipIf(not torch.cuda.is_available(), "HiCache write-back requires CUDA")
class TestPageFirstWriteBackRuns(CustomTestCase):
    def _check(self, dst_pages, ranges, staging_pages=None):
        for page_tokens in PAGE_TOKENS:
            with self.subTest(page_tokens=page_tokens, dst_pages=dst_pages):
                self._write_back(page_tokens, dst_pages, ranges, staging_pages)

    def _write_back(self, page_tokens, dst_pages, ranges, staging_pages):
        page_bytes = page_tokens * LAYERS * DIM * 2
        self.assertEqual(page_bytes % mmap.PAGESIZE, 0)
        source_pages = HOST_PAGES + 3
        generator = torch.Generator().manual_seed(1234 + page_tokens)
        sources = [
            torch.randint(
                -(2**15),
                2**15,
                (source_pages * page_tokens, DIM),
                generator=generator,
                dtype=torch.int16,
            ).to("cuda")
            for _ in range(LAYERS)
        ]
        # Includes a repeated source page when more than three pages move.
        src_pages = [(3 * i + 1) % 9 for i in range(len(dst_pages))]

        host = _HostPages(page_bytes, ranges)
        try:
            dst = host.flat.view(HOST_PAGES * page_tokens, LAYERS, DIM)
            expected = dst.clone()
            for src_page, dst_page in zip(src_pages, dst_pages):
                rows = slice(src_page * page_tokens, (src_page + 1) * page_tokens)
                expected[dst_page * page_tokens : (dst_page + 1) * page_tokens] = (
                    torch.stack([source[rows] for source in sources], dim=1).cpu()
                )

            def tokens(pages, device):
                starts = torch.tensor(pages, dtype=torch.int64) * page_tokens
                return (
                    (starts[:, None] + torch.arange(page_tokens)).flatten().to(device)
                )

            staging = torch.empty(
                ((staging_pages or len(dst_pages)) * page_tokens, LAYERS, DIM),
                dtype=torch.bfloat16,
                device="cuda",
            )
            pointers = torch.tensor(
                [source.data_ptr() for source in sources],
                dtype=torch.uint64,
                device="cuda",
            )
            transfer_hicache_all_layer_mla_staged_lf_pf(
                pointers,
                tokens(src_pages, "cuda"),
                tokens(dst_pages, "cpu"),
                staging,
                dst.view(torch.bfloat16),
                page_size=page_tokens,
            )
            torch.cuda.synchronize()
            wrong = (dst != expected).flatten(1).any(dim=1)
            wrong_pages = sorted(
                set((wrong.nonzero().flatten() // page_tokens).tolist())
            )
            self.assertEqual(
                wrong_pages, [], f"host pages with wrong bytes: {wrong_pages}"
            )
        finally:
            torch.cuda.synchronize()
            host.release()

    def test_adjacent_pages_in_one_pinned_range(self):
        # One run of four pages; the first and the last host page keep the sentinel.
        self._check([2, 3, 4, 5], ranges=[(0, HOST_PAGES)])
        # A run that ends on the last byte of the range.
        self._check([5, 6, 7], ranges=[(0, HOST_PAGES)])

    def test_non_adjacent_pages(self):
        # Descending and scattered pages: no two consecutive entries are host neighbours.
        self._check([6, 4, 2, 0], ranges=[(0, HOST_PAGES)])
        # Two runs separated by a gap, then a page that precedes its predecessor.
        self._check([0, 1, 4, 5, 3], ranges=[(0, HOST_PAGES)])

    def test_run_crossing_two_pinned_ranges(self):
        # Pages 0-3 and 4-7 are pinned by separate calls. Pages 2..5 are adjacent
        # in host memory, yet one copy over both ranges is rejected by the driver
        # (cudaErrorInvalidValue), so the run must end at the range boundary.
        two = [(0, 4), (4, HOST_PAGES)]
        self._check([2, 3, 4, 5], ranges=two)
        # Runs that end exactly at, and start exactly on, the boundary.
        self._check([0, 1, 2, 3], ranges=two)
        self._check([4, 5, 6, 7], ranges=two)
        # Every page of both ranges in one call.
        self._check(list(range(HOST_PAGES)), ranges=two)

    def test_pinned_range_next_to_pageable_memory(self):
        # Only pages 0-3 are pinned; the run 2..5 leaves the pinned range.
        self._check([2, 3, 4, 5], ranges=[(0, 4)])
        # Only pages 4-7 are pinned; the run 2..5 enters the pinned range.
        self._check([2, 3, 4, 5], ranges=[(4, HOST_PAGES)])

    def test_unpinned_destination(self):
        # Pageable memory: the driver tracks no range around these pages.
        self._check([1, 2, 3, 6, 0], ranges=[])

    def test_staging_reuse_splits_a_run(self):
        # Staging holds two pages, so the five-page run leaves as three launches.
        self._check([1, 2, 3, 4, 5], ranges=[(0, 4), (4, HOST_PAGES)], staging_pages=2)


if __name__ == "__main__":
    unittest.main()
