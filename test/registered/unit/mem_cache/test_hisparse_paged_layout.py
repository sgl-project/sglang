"""Row geometry of HiSparse paged residency: paging works in rows of a pool, which
hold one token on DSA and one compressed entry (4 tokens) on DeepSeek-V4's ratio-4
layers. A wrong row position would register, evict or free another request's rows."""

from types import SimpleNamespace

import torch

from sglang.srt.managers.hisparse_paging import HiSparsePagingManager
from sglang.srt.mem_cache.hisparse_paged_layout import (
    HiSparsePagedGeometry,
    logical_rows,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FULL_PAGE = 256  # DeepSeek-V4 logical page, in tokens
C4_PAGE = 64  # its ratio-4 page, in compressed rows


def _v4_req_to_token(pages):
    """One request whose logical pages (256 tokens each) are `pages`, in order."""
    locs = torch.cat([torch.arange(p * FULL_PAGE, (p + 1) * FULL_PAGE) for p in pages])
    return locs.to(torch.int32).unsqueeze(0)


class TestLogicalRows(CustomTestCase):
    def test_ratio_one_is_the_request_row_slice(self):
        req_to_token = torch.randperm(4 * 512).to(torch.int32).view(4, 512)
        for start, end, step in (
            (0, 512, 64),
            (64, 448, 64),
            (63, 448, 64),
            (5, 300, 1),
        ):
            got = logical_rows(req_to_token, 2, start, end, step, 1)
            want = req_to_token[2, start:end:step]
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue(torch.equal(got, want))

    def test_ratio_four_gives_the_compressed_slot_of_each_row(self):
        pages = [7, 2, 11]
        req_to_token = _v4_req_to_token(pages)
        rows = torch.arange(len(pages) * C4_PAGE)
        # Row p holds tokens 4p..4p+3 of logical page pages[p // 64], at C4 slot page * 64 + p % 64.
        want = torch.tensor(pages)[rows // C4_PAGE] * C4_PAGE + rows % C4_PAGE
        self.assertTrue(
            torch.equal(logical_rows(req_to_token, 0, 0, len(rows), 1, 4).long(), want)
        )
        # The first row of every page, as registration and release walk them.
        firsts = logical_rows(req_to_token, 0, 0, len(rows), C4_PAGE, 4).long()
        self.assertEqual(firsts.tolist(), [p * C4_PAGE for p in pages])
        lasts = logical_rows(req_to_token, 0, C4_PAGE - 1, len(rows), C4_PAGE, 4).long()
        self.assertEqual((lasts - firsts).tolist(), [C4_PAGE - 1] * len(pages))
        # Every token of a row maps to that row (the compressor writes at the closing one).
        closing = req_to_token[0, 3::4].long() // 4
        self.assertTrue(torch.equal(closing, want))


class TestGeometry(CustomTestCase):
    def test_page_bytes(self):
        dsa = HiSparsePagedGeometry(
            page_rows=64, row_stride=656, compress_ratio=1, row_copy="linear"
        )
        # A V4 ratio-4 page: 64 slots of 584 bytes padded to 37440 = 64 x 585.
        v4 = HiSparsePagedGeometry(
            page_rows=64,
            row_stride=585,
            compress_ratio=4,
            row_copy="dsv4_split",
            rowcache_needs_prefetch=False,
        )
        self.assertEqual(dsa.page_bytes, 64 * 656)
        self.assertEqual(v4.page_bytes, 37440)
        with self.assertRaises(ValueError):
            HiSparsePagedGeometry(
                page_rows=64, row_stride=585, compress_ratio=4, row_copy="strided"
            )


class TestPagingRowPositions(CustomTestCase):
    def _paging(self, ratio, req_to_token, hs_spec_res=False):
        paging = object.__new__(HiSparsePagingManager)
        paging._coordinator = SimpleNamespace(
            page_size=C4_PAGE,
            hs_spec_res=hs_spec_res,
            hs_geo=HiSparsePagedGeometry(
                page_rows=C4_PAGE,
                row_stride=585,
                compress_ratio=ratio,
                row_copy="dsv4_split" if ratio > 1 else "linear",
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        )
        return paging

    @staticmethod
    def _req(allocated, committed=None):
        return SimpleNamespace(
            kv=SimpleNamespace(
                kv_allocated_len=allocated,
                kv_committed_len=allocated if committed is None else committed,
            )
        )

    def test_sealable_end_counts_whole_pages_of_rows(self):
        paging = self._paging(4, _v4_req_to_token([1, 2, 3]))
        # 600 tokens: 150 rows written, the page holding row 149 still open -> rows [0, 128)
        self.assertEqual(paging.sealable_end(self._req(600)), 128)
        # 516 tokens: 129 rows; row 128 opened the third page
        self.assertEqual(paging.sealable_end(self._req(516)), 128)
        # 512 tokens: 128 rows; the page holding row 127 is the one being written
        self.assertEqual(paging.sealable_end(self._req(512)), 64)
        # verify may rewrite rows at or past the committed length
        paging = self._paging(4, _v4_req_to_token([1, 2, 3]), hs_spec_res=True)
        self.assertEqual(paging.sealable_end(self._req(700, committed=520)), 128)

    def test_sealable_end_ratio_one_is_unchanged(self):
        paging = self._paging(1, torch.zeros((1, 1024), dtype=torch.int32))
        for allocated in (1, 64, 65, 128, 129, 700):
            self.assertEqual(
                paging.sealable_end(self._req(allocated)), (allocated - 1) // 64 * 64
            )

    def test_release_walks_the_pages_of_rows(self):
        paging = self._paging(4, _v4_req_to_token([5, 9, 6]))
        self.assertEqual(
            paging._req_rows(0, 0, 3 * C4_PAGE, C4_PAGE).tolist(),
            [5 * C4_PAGE, 9 * C4_PAGE, 6 * C4_PAGE],
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
