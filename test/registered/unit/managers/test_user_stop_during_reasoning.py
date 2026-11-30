"""Regression for user stops during the reasoning phase.

A thinking model often quotes the user's stop string verbatim while planning
("...end with fei chang jingcai, ok"). The stop check used to terminate the
request the moment the string appeared inside the thinking block, so the final
answer was never produced. While the request is still reasoning, user-provided
stop strings / stop regex and stop_token_ids must not apply; system eos and the
think_end detection still do. Drives the real `Req.update_finish_state` with a
fake tokenizer; pure CPU."""

import unittest
from array import array

from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

STOP_ID = 1
EOS_ID = 2
USER_STOP_TOKEN_ID = 3
# Token id -> decoded text; decode() concatenates (10-39 are lowercase letters).
ID_TO_TEXT = {
    STOP_ID: "STOP",
    EOS_ID: "",
    USER_STOP_TOKEN_ID: "z",
    **{i: chr(ord("a") + i % 26) for i in range(10, 40)},
}


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


class _MockTokenizerForNormalize:
    """Mock tokenizer for normalize() - returns char-count as token list."""

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))  # One "token" per character


def _make_req(output_ids, *, track_reasoning, stop=None, stop_token_ids=None):
    sp = SamplingParams(max_new_tokens=1000, stop=stop, stop_token_ids=stop_token_ids)
    sp.normalize(tokenizer=_MockTokenizerForNormalize())
    req = Req(
        rid="t",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids=frozenset({EOS_ID}),
        vocab_size=10_000,
        require_reasoning=track_reasoning,
        track_reasoning=track_reasoning,
    )
    req.tokenizer = _FakeTokenizer()
    req.output_ids = array("q", output_ids)
    return req


class TestUserStopDuringReasoning(unittest.TestCase):
    def test_stop_str_inside_thinking_does_not_finish(self):
        # "STOP" is accepted by this step while the request is still reasoning;
        # the request must keep going instead of terminating on it.
        req = _make_req(self.STOP_AT_TAIL, track_reasoning=True, stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertFalse(req.finished())

    # Stop lands in the token accepted by *this* step, which is where the
    # scheduler's stop check looks (earlier tokens were checked by their own
    # steps). Tokens decode as: 10->"k", 11->"l", STOP_ID->"STOP".
    STOP_AT_TAIL = [10, 11, STOP_ID]

    def test_stop_str_finishes_once_reasoning_is_over(self):
        req = _make_req(self.STOP_AT_TAIL, track_reasoning=True, stop=["STOP"])
        req._is_reasoning_over = True
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 3)

    def test_stop_regex_inside_thinking_does_not_finish(self):
        req = _make_req(self.STOP_AT_TAIL, track_reasoning=True)
        req.sampling_params.stop_regex_strs = ["ST"]
        req.sampling_params.stop_regex_max_len = 2
        req.update_finish_state(new_accepted_len=1)
        self.assertFalse(req.finished())

    def test_user_stop_token_inside_thinking_does_not_finish(self):
        req = _make_req(
            [10, 11, USER_STOP_TOKEN_ID],
            track_reasoning=True,
            stop_token_ids=[USER_STOP_TOKEN_ID],
        )
        req.update_finish_state(new_accepted_len=1)
        self.assertFalse(req.finished())

    def test_user_stop_token_finishes_once_reasoning_is_over(self):
        req = _make_req(
            [10, 11, USER_STOP_TOKEN_ID],
            track_reasoning=True,
            stop_token_ids=[USER_STOP_TOKEN_ID],
        )
        req._is_reasoning_over = True
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, USER_STOP_TOKEN_ID)

    def test_eos_still_finishes_inside_thinking(self):
        # The system eos is how reasoning ends; it must keep working.
        req = _make_req([10, 11, EOS_ID], track_reasoning=True, stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, EOS_ID)

    def test_length_cap_still_applies_inside_thinking(self):
        req = _make_req([10, 11, 12], track_reasoning=True, stop=["STOP"])
        req.sampling_params.max_new_tokens = 3
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.to_json()["type"], "length")

    # --- non-reasoning models: the guard must not disable user stops ---
    def test_non_reasoning_model_user_stop_still_finishes(self):
        req = _make_req([10, 11, STOP_ID], track_reasoning=False, stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")

    def test_non_reasoning_model_user_stop_token_still_finishes(self):
        req = _make_req(
            [10, 11, USER_STOP_TOKEN_ID],
            track_reasoning=False,
            stop_token_ids=[USER_STOP_TOKEN_ID],
        )
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, USER_STOP_TOKEN_ID)

    def test_track_reasoning_defaults_off(self):
        # Other Req construction sites (PD, dummy requests) rely on the default.
        sp = SamplingParams(max_new_tokens=10)
        sp.normalize(tokenizer=_MockTokenizerForNormalize())
        req = Req(
            rid="t",
            origin_input_text="",
            origin_input_ids=array("q", [0]),
            sampling_params=sp,
            eos_token_ids=frozenset(),
            vocab_size=10_000,
        )
        self.assertFalse(req.track_reasoning)


if __name__ == "__main__":
    unittest.main()
