"""Page allocation in the HF3FS metadata server: reservations that find no
free or evictable page report -1 instead of raising, and a duplicate
confirm_write for the same key releases the page it overwrites."""

import unittest

from sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server import (
    RankMetadata,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestRankMetadataPages(CustomTestCase):
    def test_reserve_with_all_pages_in_flight_reports_no_page(self):
        metadata = RankMetadata(num_pages=2)
        first = metadata.reserve_and_allocate_page_indices([("k1", ""), ("k2", "")])
        self.assertEqual(sorted(page for _, page in first), [0, 1])

        third = metadata.reserve_and_allocate_page_indices([("k3", "")])
        self.assertEqual(third, [(False, -1)])
        self.assertEqual(metadata.free_pages, [])
        self.assertEqual(metadata.key_to_index, {})

    def test_reserve_still_evicts_cached_key_when_free_pages_run_out(self):
        metadata = RankMetadata(num_pages=1)
        self.assertEqual(
            metadata.reserve_and_allocate_page_indices([("k1", "")]), [(False, 0)]
        )
        metadata.confirm_write([("k1", 0)], [])

        self.assertEqual(
            metadata.reserve_and_allocate_page_indices([("k2", "")]), [(False, 0)]
        )
        self.assertEqual(list(metadata.key_to_index), [])

    def test_conflicting_confirm_releases_overwritten_page(self):
        metadata = RankMetadata(num_pages=2)
        ((_, first_page),) = metadata.reserve_and_allocate_page_indices([("same", "")])
        ((_, second_page),) = metadata.reserve_and_allocate_page_indices(
            [("same", "")]
        )
        self.assertNotEqual(first_page, second_page)

        metadata.confirm_write([("same", first_page)], [])
        metadata.confirm_write([("same", second_page)], [])

        self.assertEqual(dict(metadata.key_to_index), {"same": second_page})
        self.assertEqual(metadata.free_pages, [first_page])
        metadata.delete_keys(["same"])
        self.assertEqual(sorted(metadata.free_pages), [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
