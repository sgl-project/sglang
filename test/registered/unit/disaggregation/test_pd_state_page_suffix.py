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
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import _send_state_indices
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
        state_types=list(PAGE_STATES), state_sub_pools=[None] * len(PAGE_STATES)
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


if __name__ == "__main__":
    unittest.main()
