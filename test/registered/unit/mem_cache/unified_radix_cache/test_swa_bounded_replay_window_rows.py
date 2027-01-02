"""Decoder SWA bounded replay: a running request must keep its own window rows.

An extend writes the late layers' window KV for its last window only. A prompt
that ends inside a page a longer prompt has already published used to be repointed
to that prompt's rows by the insert behind its prefill, and its next decode step
read late-layer rows that were never written.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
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
        self.free = (
            self.allocator.full_available_size(),
            self.allocator.swa_available_size(),
        )
        self.late = set()  # rows whose late layers were written

    def _prefill(self, tokens, *, prompt=None, session=None):
        """One extend of ``tokens``, then the insert behind it. They are the whole
        prompt, or the first chunk of ``prompt``."""
        req, rows = self._make_inflight_req(
            self.cache, self.allocator, self.pool, tokens, [], allocated=True
        )
        if prompt is not None:
            req.origin_input_ids = array("q", prompt)
            req.full_untruncated_fill_ids = array("q", prompt)
        if session is not None:
            req.session = session
            self.cache.maybe_hand_to_session(req)
        rows = rows[: len(tokens)].tolist()
        self.late -= set(rows)
        self.late |= set(rows[-WINDOW:])
        checkpoint_kv_cache(req, self.cache)
        return req, rows

    def _record_interior_inserts(self):
        """The prefix the tree owns behind each interior insert of a checkpoint."""
        reached = []
        consume = self.cache._consume_retained_covers

        def record(req, covers, protected):
            reached.append(protected)
            return consume(req, covers, protected)

        return reached, mock.patch.object(
            self.cache, "_consume_retained_covers", record
        )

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

    def test_interior_resume_points_below_the_window_reach_their_positions(self):
        """An interior point below the window the next step reads is inserted whole
        even where the tree already holds its pages."""
        tokens = self._published()
        reached, recording = self._record_interior_inserts()
        with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(PAGE), recording:
            req, _ = self._prefill(tokens)
        self.assertEqual(reached, [256, 512, 768])
        self.assertEqual(len(set(self._window(req, len(tokens))) - self.late), 0)
        self._finish(req)
        self.cache.sanity_check()

    def test_interior_resume_point_inside_the_window_keeps_written_rows(self):
        """768 is on the grid but inside the window behind 800, whether the prompt or
        only its first chunk ends there."""
        tokens = self._published()
        for prompt in (tokens[:800], tokens):
            with self.subTest(prompt=len(prompt)):
                reached, recording = self._record_interior_inserts()
                with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(PAGE), recording:
                    req, _ = self._prefill(tokens[:800], prompt=prompt)
                self.assertEqual(len(set(self._window(req, 800)) - self.late), 0)
                self.assertEqual(reached, [256, 512])
                self._finish(req)
                self.cache.sanity_check()

    def test_interior_resume_point_inside_the_window_is_inserted_when_new(self):
        """Nothing is given up where the tree does not hold the page yet."""
        self._published()
        reached, recording = self._record_interior_inserts()
        with envs.SGLANG_SWA_L1_CHECKPOINT_INTERVAL.override(PAGE), recording:
            req, _ = self._prefill(list(range(3001, 3801)))
        self.assertEqual(reached, [256, 512, 768])
        self.assertEqual(len(set(self._window(req, 800)) - self.late), 0)
        self._finish(req)
        self.cache.sanity_check()

    def test_first_turn_of_a_streaming_session_keeps_its_window_rows(self):
        """A first turn owns its session's record and still publishes its prompt."""
        tokens = self._published()
        session = SimpleNamespace(
            session_id="s", streaming=True, history_namespace=None
        )
        req, rows = self._prefill(tokens[:800], session=session)
        self.assertTrue(self.cache.session.checkpoints_into_tree(req))
        self.assertEqual(len(set(self._window(req, 800)) - self.late), 0)
        self.assertEqual(req.kv.cache_protected_len, 512)
        self._finish(req)

        # The next turn continues on the session's own rows and publishes nothing.
        turn = self._make_req_on_session(
            tokens[:800] + list(range(5001, 5101)), session
        )
        self.assertEqual(turn.prefix_len, 800)
        self.assertEqual(self._window(turn, 800), rows[800 - WINDOW + 1 :])
        self.assertEqual(len(set(self._window(turn, 800)) - self.late), 0)
        self.assertFalse(self.cache.session.checkpoints_into_tree(turn))
        checkpoint_kv_cache(turn, self.cache)
        self.assertEqual(self._window(turn, 800), rows[800 - WINDOW + 1 :])
        self._finish(turn)
        self.cache.session.release_session(session.session_id)
        self.cache.sanity_check()
        self._assert_no_rows_leaked()

    def _make_req_on_session(self, tokens, session):
        """A later turn, its 100 new tokens in the rest of the record's last page."""
        turn = Req(
            rid="turn",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        turn.session = session
        turn.init_next_round_input(self.cache)
        self.cache.maybe_hand_to_session(turn)
        start, end = turn.prefix_len, len(tokens)
        row = self.pool.req_to_token[turn.kv.req_pool_idx]
        new = row[start - 1] + torch.arange(1, end - start + 1)
        self.pool.write((turn.kv.req_pool_idx, slice(start, end)), new.to(row.dtype))
        turn.extend_end = turn.kv.kv_committed_len = turn.kv.kv_allocated_len = end
        return turn

    def _assert_no_rows_leaked(self):
        """Once the tree is emptied, every row is free again."""
        self.cache.evict(EvictParams(num_tokens=4096))
        self.assertEqual(self.allocator.full_available_size(), self.free[0])
        self.assertEqual(self.allocator.swa_available_size(), self.free[1])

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
