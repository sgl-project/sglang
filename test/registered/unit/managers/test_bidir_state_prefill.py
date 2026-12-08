"""A block-bidirectional state-only prefill may match its whole state block."""

import unittest
from array import array

from sglang.srt.managers.req import Req
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

STATE = list(range(10, 74))


def _req(prompt, bidir_prefix_len, *, max_new_tokens=0, return_logprob=False):
    sampling_params = SamplingParams(max_new_tokens=max_new_tokens)
    sampling_params.normalize(None)
    return Req(
        rid="r",
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=sampling_params,
        return_logprob=return_logprob,
        bidir_prefix_len=bidir_prefix_len,
    )


class TestBidirStatePrefill(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_state_prefill_may_match_the_whole_state(self):
        req = _req(STATE, len(STATE))
        self.assertTrue(req.is_bidir_state_prefill())
        limit = req._compute_max_prefix_len(len(STATE), match_whole_state=True)
        self.assertEqual(limit, len(STATE))

    def test_whole_state_match_is_opt_in(self):
        req = _req(STATE, len(STATE))
        self.assertEqual(req._compute_max_prefix_len(len(STATE)), len(STATE) - 1)

    def test_requests_that_need_a_forward_keep_the_cap(self):
        question = STATE + [5, 6, 7]
        cases = {
            "question": _req(question, len(STATE)),
            "generates": _req(STATE, len(STATE), max_new_tokens=1),
            "logprobs": _req(STATE, len(STATE), return_logprob=True),
            "causal": _req(STATE, -1),
        }
        for name, req in cases.items():
            with self.subTest(name):
                self.assertFalse(req.is_bidir_state_prefill())
                limit = req._compute_max_prefix_len(
                    len(req.origin_input_ids), match_whole_state=True
                )
                self.assertLess(limit, len(req.origin_input_ids))
        # A question request still reuses exactly the state block.
        limit = cases["question"]._compute_max_prefix_len(
            len(question), match_whole_state=True
        )
        self.assertEqual(limit, len(STATE))

    def test_fully_cached_needs_the_whole_state(self):
        req = _req(STATE, len(STATE))
        req.prefix_len = len(STATE) - 1
        self.assertFalse(req.bidir_state_fully_cached())
        req.prefix_len = len(STATE)
        self.assertTrue(req.bidir_state_fully_cached())
        question = _req(STATE + [5], len(STATE))
        question.prefix_len = len(STATE)
        self.assertFalse(question.bidir_state_fully_cached())


if __name__ == "__main__":
    unittest.main()
