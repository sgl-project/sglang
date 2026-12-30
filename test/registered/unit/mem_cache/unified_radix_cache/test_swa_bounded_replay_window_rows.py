"""Decoder SWA bounded replay: a running request must keep its own window rows.

An extend writes the late layers' window KV for its last window only. A prompt
that ends inside a page a longer prompt has already published used to be repointed
to that prompt's rows by the insert behind its prefill, and its next decode step
read late-layer rows that were never written.
"""

import unittest
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.core import (
    UnifiedRadixCacheDecoderSwaBoundedReplayHoldBackFixtures,
)
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

WINDOW, PAGE = 128, 256


class TestBoundedReplayKeepsWindowRows(
    UnifiedRadixCacheDecoderSwaBoundedReplayHoldBackFixtures, CustomTestCase
):
    def setUp(self):
        self.cfg = CacheConfig(
            page_size=PAGE,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=WINDOW,
            decoder_swa_bounded_replay=True,
            kv_size=4096,
            max_context_len=1024,
        )
        # The rows' bookkeeping needs no accelerator.
        with mock.patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            self.cache, self.allocator, self.pool = build_fixture(self.cfg)
        self.late = set()  # rows whose late layers were written

    def _prefill(self, tokens):
        """One extend of the whole prompt, then the insert behind it."""
        req, rows = self._make_inflight_req(
            self.cache, self.allocator, self.pool, tokens, [], allocated=True
        )
        rows = rows[: len(tokens)].tolist()
        self.late -= set(rows)
        self.late |= set(rows[-WINDOW:])
        checkpoint_kv_cache(req, self.cache)
        return req, rows

    def _window(self, req, length):
        """The rows the step behind a prompt of ``length`` tokens reads."""
        row = self.pool.req_to_token[req.kv.req_pool_idx]
        return row[length - WINDOW + 1 : length].tolist()

    def _finish(self, req):
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, self.cache, checkpoint=True)

    def _published(self):
        # 900 - 128 > 768: the late layers of the published page are unwritten.
        tokens = list(range(1, 901))
        req, _ = self._prefill(tokens)
        self.assertEqual(req.kv.cache_protected_len, 768)
        self._finish(req)
        return tokens

    def test_shorter_prompt_in_a_published_page_reads_written_rows(self):
        tokens = self._published()
        for length in (769, 800, 868, 895):
            with self.subTest(length=length):
                req, _ = self._prefill(tokens[:length])
                unwritten = set(self._window(req, length)) - self.late
                self.assertEqual(len(unwritten), 0)
                self._finish(req)
                self.cache.sanity_check()

    def test_published_page_still_serves_a_longer_prompt(self):
        tokens = self._published()
        req, _ = self._prefill(tokens[:800])
        self._finish(req)
        longer = tokens[:768] + list(range(2001, 2129))
        self.assertEqual(self._matched_len(self.cache, longer), 768)
        self.cache.sanity_check()

    def test_insert_is_whole_without_a_published_page(self):
        self._published()
        req, _ = self._prefill(list(range(3001, 3801)))
        self.assertEqual(req.kv.cache_protected_len, 768)
        self.assertEqual(len(set(self._window(req, 800)) - self.late), 0)
        self._finish(req)
        self.cache.sanity_check()

    def test_interior_resume_points_reach_their_positions(self):
        """Interior points lie a window or more below the request's end, so they are
        inserted whole even where the tree already holds their pages."""
        tokens = self._published()
        reached = []
        consume = self.cache._consume_retained_covers

        def record(req, covers, protected):
            reached.append(protected)
            return consume(req, covers, protected)

        with (
            envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(PAGE),
            mock.patch.object(self.cache, "_consume_retained_covers", record),
        ):
            req, _ = self._prefill(tokens)
        self.assertEqual(reached, [256, 512, 768])
        self.assertEqual(len(set(self._window(req, len(tokens))) - self.late), 0)
        self._finish(req)
        self.cache.sanity_check()

    def test_window_above_the_published_page_is_inserted(self):
        tokens = self._published()
        # 900 - 128 >= 768: the window lies above the shared page.
        req, _ = self._prefill(tokens[:768] + list(range(4001, 4133)))
        self.assertEqual(req.kv.cache_protected_len, 768)
        self.assertEqual(len(set(self._window(req, 900)) - self.late), 0)
        self._finish(req)
        self.cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
