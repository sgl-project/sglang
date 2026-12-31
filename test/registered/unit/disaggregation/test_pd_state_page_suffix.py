"""Page-addressed PD states must skip the decode's cached prefix.

A decode row returned to the free list keeps the pages of its previous
occupant, and a HiCache restore fills the L2 part of the prefix only when it
commits. Offering prefill the whole sequence for the states addressed by KV
page therefore hands it pages this request does not own.
"""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVReceiver
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import _send_state_indices
from sglang.srt.disaggregation.utils import (
    PAGE_STATE_SUFFIX_LAYOUT,
    drop_cached_state_pages,
    get_page_state_layout,
)
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
# The states keyed by KV page, all of which pair the two peers page by page.
PAGE_STATES = (
    StateType.QSA_COMPRESSED,
    StateType.MINIMAX_DENSE_KV,
    StateType.BLOCK_SCALE,
    StateType.MINIMAX_INDEX_K,
)
# Decode: one page held in L1, one still owned by the row's previous occupant
# while the L2 restore is in flight, and one the transfer fills.
CACHED, STALE, SUFFIX = 7, 37, 11
PREFILL_PAGES = [2, 3, 4]


def _request(pages, prefix_len):
    """A request whose row points at `pages`, with `prefix_len` cached."""
    seq_len = len(pages) * PAGE
    req = Req(
        rid="0",
        origin_input_text="",
        origin_input_ids=list(range(seq_len)),
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    req.kv.req_pool_idx = 0
    req.extend_end = seq_len
    req.disagg_decode_prefix_len = prefix_len
    tokens = torch.tensor(pages)[:, None] * PAGE + torch.arange(PAGE)
    req_to_token = torch.zeros((1, seq_len), dtype=torch.int64)
    req_to_token[0] = tokens.reshape(-1)
    return req, req_to_token, seq_len


def _kv_args():
    return SimpleNamespace(
        state_types=list(PAGE_STATES),
        state_sub_pools=[None] * len(PAGE_STATES),
        page_size=PAGE,
    )


def _decode_payloads(req, req_to_token, prefix_len, seq_len):
    queue = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        token_to_kv_pool=SimpleNamespace(page_size=PAGE),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=PAGE),
        kv_manager=SimpleNamespace(kv_args=_kv_args()),
    )
    return DecodePreallocQueue.state_transfer_payloads(
        queue, req, total_prefix_len=prefix_len, seq_len=seq_len
    )


def _prefill_payloads(req, req_to_token):
    scheduler = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        token_to_kv_pool_allocator=SimpleNamespace(
            page_size=PAGE, get_kvcache=lambda: SimpleNamespace()
        ),
        disagg_prefill_bootstrap_queue=SimpleNamespace(
            kv_manager=SimpleNamespace(kv_args=_kv_args()),
            draft_kv_ring=None,
            corrector_context=None,
        ),
    )
    return _send_state_indices(scheduler, req, False)[1]


class TestPdStatePageSuffix(CustomTestCase):
    def test_a_restoring_prefix_page_is_never_offered_to_prefill(self):
        """The L2 gap still holds another request's page, so neither it nor
        the cached page may appear in the destination list."""
        prefix_len = 2 * PAGE
        decode_req, decode_row, seq_len = _request([CACHED, STALE, SUFFIX], prefix_len)
        prefill_req, prefill_row, _ = _request(PREFILL_PAGES, prefix_len)

        decode = _decode_payloads(decode_req, decode_row, prefix_len, seq_len)
        prefill = _prefill_payloads(prefill_req, prefill_row)

        for state, dst, src in zip(PAGE_STATES, decode, prefill):
            with self.subTest(state=state):
                np.testing.assert_array_equal(dst, [SUFFIX])
                np.testing.assert_array_equal(src, [PREFILL_PAGES[-1]])

    def test_a_full_hit_sends_nothing(self):
        """Nothing is left to transfer, so both peers offer an empty list."""
        pages = [CACHED, STALE]
        prefix_len = len(pages) * PAGE
        decode_req, decode_row, seq_len = _request(pages, prefix_len)
        prefill_req, prefill_row, _ = _request(PREFILL_PAGES[:2], prefix_len)

        decode = _decode_payloads(decode_req, decode_row, prefix_len, seq_len)
        prefill = _prefill_payloads(prefill_req, prefill_row)

        for state, dst, src in zip(PAGE_STATES, decode, prefill):
            with self.subTest(state=state):
                self.assertEqual(len(dst), 0)
                self.assertEqual(len(src), 0)

    def test_without_a_cached_prefix_the_whole_sequence_is_sent(self):
        """The decode that caches nothing keeps its previous behaviour."""
        pages = [CACHED, STALE, SUFFIX]
        decode_req, decode_row, seq_len = _request(pages, 0)
        prefill_req, prefill_row, _ = _request(PREFILL_PAGES, 0)

        decode = _decode_payloads(decode_req, decode_row, 0, seq_len)
        prefill = _prefill_payloads(prefill_req, prefill_row)

        for state, dst, src in zip(PAGE_STATES, decode, prefill):
            with self.subTest(state=state):
                np.testing.assert_array_equal(dst, pages)
                np.testing.assert_array_equal(src, PREFILL_PAGES)


class TestPdStatePageSuffixMixedVersions(CustomTestCase):
    """An older peer lists every page of the QSA and dense MiniMax states, the
    cached prefix included, and a page-count mismatch stops the sender."""

    PAGES = [CACHED, STALE, SUFFIX]

    def _info(self, state_pages, prefix_len):
        cached = prefix_len // PAGE
        return SimpleNamespace(
            decode_prefix_len=prefix_len,
            dst_kv_indices=np.array(self.PAGES[cached:], dtype=np.int32),
            dst_state_indices=state_pages,
        )

    def test_prefill_takes_only_the_uncached_pages_of_an_older_decode(self):
        prefix_len = 2 * PAGE
        full, suffix = self.PAGES, [SUFFIX]
        info = self._info([full, full, suffix, suffix], prefix_len)

        kv_args = _kv_args()
        manager = SimpleNamespace(
            _closed_rooms=None,
            kv_args=kv_args,
            kv_layout=get_page_state_layout(kv_args),
            transfer_infos={},
        )
        CommonKVManager._record_transfer_info_locked(
            manager, 7, "peer", info, required_dst_info_num=2
        )
        self.assertIs(manager.transfer_infos[7]["peer"], info)

        prefill_req, prefill_row, _ = _request(PREFILL_PAGES, prefix_len)
        for state, dst, src in zip(
            PAGE_STATES,
            info.dst_state_indices,
            _prefill_payloads(prefill_req, prefill_row),
        ):
            with self.subTest(state=state):
                np.testing.assert_array_equal(dst, [SUFFIX])
                self.assertEqual(len(dst), len(src))

    def test_prefill_keeps_what_a_current_decode_lists(self):
        for prefix_len in (0, 2 * PAGE, None):
            with self.subTest(prefix_len=prefix_len):
                pages = self.PAGES[(prefix_len or 0) // PAGE :]
                info = self._info([pages] * len(PAGE_STATES), prefix_len or 0)
                info.decode_prefix_len = prefix_len
                drop_cached_state_pages(_kv_args(), info)
                for dst in info.dst_state_indices:
                    np.testing.assert_array_equal(dst, pages)

    def test_decode_offers_no_prefix_to_a_prefill_that_sends_every_page(self):
        def skips(decode_layout, prefill_layout):
            # The property reads the two layouts and nothing else.
            receiver = SimpleNamespace(
                kv_mgr=SimpleNamespace(kv_layout=decode_layout),
                prefill_info=SimpleNamespace(kv_layout=prefill_layout),
            )
            return CommonKVReceiver.skips_cached_state_pages.fget(receiver)

        self.assertEqual(get_page_state_layout(_kv_args()), PAGE_STATE_SUFFIX_LAYOUT)
        self.assertIsNone(
            get_page_state_layout(SimpleNamespace(state_types=[StateType.DSA]))
        )
        self.assertTrue(skips(PAGE_STATE_SUFFIX_LAYOUT, PAGE_STATE_SUFFIX_LAYOUT))
        self.assertFalse(skips(PAGE_STATE_SUFFIX_LAYOUT, None))
        self.assertTrue(skips(None, None))


if __name__ == "__main__":
    unittest.main()
