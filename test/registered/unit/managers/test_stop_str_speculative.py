"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
a fake tokenizer; pure CPU. Each test guards a distinct branch of
`_locate_str_stop_finished_len` / `_check_str_based_finish`."""

import unittest
from array import array

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

# Token id -> decoded text; decode() concatenates. Distinct symbols so no
# accidental cross-matches (10-39 are lowercase letters).
STOP_ID = 1
EOS_ID = 2
THINK_START_ID = 79
THINK_END_ID = 80
# A think-end marker split across several tokens, as in Kimi K3.
K3_THINK_END_IDS = [81, 82, 83]
ID_TO_TEXT = {
    STOP_ID: "STOP",
    EOS_ID: "",
    **{i: chr(ord("a") + i % 26) for i in range(10, 40)},
    60: "a",
    61: ".",
    62: "b",
    63: ".",
    70: "X",
    71: "Y",
    THINK_START_ID: "<think>",
    THINK_END_ID: "</think>",
    81: "<|close|>",
    82: "think",
    83: "<|sep|>",
}

# "STOP" (index 3) sits 6 tokens back: outside the old (stop_str_max_len + 1)
# window, inside the one widened by new_accepted_len.
MIDCHUNK = [10, 11, 12, STOP_ID, 20, 21, 22, 23, 24]


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


class _MockTokenizerForNormalize:
    """Mock tokenizer for normalize() - returns char-count as token list."""

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))  # One "token" per character


def _make_req(
    output_ids,
    stop=None,
    stop_regex=None,
    eos_token_ids=frozenset(),
    require_reasoning=False,
):
    sp = SamplingParams(max_new_tokens=1000, stop=stop, stop_regex=stop_regex)
    sp.normalize(tokenizer=_MockTokenizerForNormalize())  # char-based stop_str_max_len
    req = Req(
        rid="t",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids=eos_token_ids,
        vocab_size=10_000,
        require_reasoning=require_reasoning,
    )
    req.tokenizer = _FakeTokenizer()
    req.output_ids = array("q", output_ids)
    return req


class TestStopStrSpeculative(unittest.TestCase):
    # --- _locate_str_stop_finished_len: loop match / fallback / empty loop / span ---
    def test_stop_str_midchunk(self):
        # Loop match: "STOP" (index 3) finishes; finished_len lands just past it,
        # so the 5 trailing tokens are dropped.
        req = _make_req(MIDCHUNK, stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 4)

    def test_stop_str_wins_over_eos_in_same_step(self):
        # A step accepting both the stop string and EOS must finish as
        # FINISH_MATCHED_STR with finished_len past the stop string, not as
        # FINISH_MATCHED_TOKEN trimming only the EOS token (which leaks "STOP").
        req = _make_req(
            [10, 11, STOP_ID, EOS_ID], stop=["STOP"], eos_token_ids={EOS_ID}
        )
        req.update_finish_state(new_accepted_len=4)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 3)

    def test_stop_str_at_chunk_end_uses_full_len(self):
        # Stop is the last token -> loop never matches before the full window ->
        # fallback returns len(output_ids).
        req = _make_req([10, 11, 12, 20, 21, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)

    def test_stop_str_non_spec_single_token(self):
        # new_accepted_len == 1: locate's range is empty -> fallback (non-spec
        # path preserved, no extra decode).
        req = _make_req([10, 11, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 3)

    def test_stop_str_spanning_two_tokens(self):
        # "XY" completes only once both tokens (70, 71) are decoded -> finished_len
        # covers both; trailing tokens dropped.
        req = _make_req([10, 11, 70, 71, 20, 21], stop=["XY"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 4)

    # --- regex matched() branch ---
    def test_stop_regex_midchunk(self):
        req = _make_req([10, 11, 70, 71, 20, 21], stop_regex=[r"XY"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"XY")
        self.assertEqual(req.finished_len, 4)

    def test_stop_regex_end_anchored_trims_at_first_match(self):
        # Documents current behavior: text "a.b." matches `\.$` at the chunk end,
        # but locate scans growing prefixes and stops at the FIRST period ("a."),
        # so finished_len == 2 and "b." is dropped.
        req = _make_req([60, 61, 62, 63], stop_regex=[r"\.$"])
        req.update_finish_state(new_accepted_len=4)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"\.$")
        self.assertEqual(req.finished_len, 2)

    def test_stop_regex_end_anchored_midchunk(self):
        """An end-anchored stop_regex that matches only after a token accepted
        mid-step ("a." in "a.b") must still finish the request."""
        req = _make_req([60, 61, 62], stop_regex=[r"[.!?]\s*$"])
        req.update_finish_state(new_accepted_len=3)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"[.!?]\s*$")
        self.assertEqual(req.finished_len, 2)


def _step(req, token_ids, think_end_ids=(THINK_END_ID,), self_opened=False):
    """One decode step as the batch result processor runs it: append the accepted
    tokens, advance the reasoning state, then check finish."""
    req.output_ids.extend(token_ids)
    if self_opened:
        req.update_self_opened_reasoning_tokens(
            list(token_ids), [THINK_START_ID], list(think_end_ids)
        )
    elif req.require_reasoning:
        req.update_reasoning_tokens(list(token_ids), list(think_end_ids))
    req.update_finish_state(len(token_ids))


class TestStopStrSkipsReasoning(unittest.TestCase):
    """With a reasoning parser the output starts inside the reasoning section.
    Models often quote the stop string while thinking; matching it there ends the
    request before any answer is produced (content == "")."""

    def _req(self, stop=("STOP",), **kw):
        return _make_req([], stop=list(stop), require_reasoning=True, **kw)

    def test_stop_inside_reasoning_is_ignored(self):
        req = self._req()
        for tok in [10, STOP_ID, 11]:
            _step(req, [tok])
        self.assertFalse(req.finished())

    def test_stop_quoted_in_reasoning_does_not_match_after_think_end(self):
        # The tail window still holds the quoted "STOP" when </think> lands; the
        # match must be limited to text after the marker.
        req = self._req()
        for tok in [10, STOP_ID, THINK_END_ID, 20, 21]:
            _step(req, [tok])
        self.assertFalse(req.finished())

    def test_stop_in_answer_matches(self):
        req = self._req()
        for tok in [10, STOP_ID, THINK_END_ID, 20, STOP_ID]:
            _step(req, [tok])
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 5)
        # "uSTOP" after the marker: the hit starts 4 characters before the end.
        self.assertEqual(req.finished_reason.offset_from_end, 4)
        self.assertEqual(req.finished_reason.to_json()["matched_offset_from_end"], 4)

    def test_chunk_spanning_think_end_ignores_reasoning_part(self):
        # Speculative decoding: one step carries the end of the reasoning, the
        # marker and the start of the answer.
        req = self._req()
        _step(req, [10, 11])
        _step(req, [STOP_ID, THINK_END_ID, 20, 21])
        self.assertFalse(req.finished())

    def test_chunk_spanning_think_end_matches_stop_in_answer_part(self):
        req = self._req()
        _step(req, [10, STOP_ID])
        _step(req, [THINK_END_ID, 20, STOP_ID, 21])
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 5)
        self.assertEqual(req.finished_reason.offset_from_end, 4)

    def test_multi_token_think_end_marker(self):
        # The marker completes in the middle of a step; only the tokens after it
        # are answer.
        req = self._req()
        _step(req, [10, STOP_ID, 81], think_end_ids=K3_THINK_END_IDS)
        self.assertFalse(req.finished())
        _step(req, [82, 83, 20, STOP_ID], think_end_ids=K3_THINK_END_IDS)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 7)
        self.assertEqual(req.finished_reason.offset_from_end, 4)

    def test_stop_regex_inside_reasoning_is_ignored(self):
        req = _make_req([], stop_regex=[r"XY"], require_reasoning=True)
        for tok in [70, 71, THINK_END_ID, 20]:
            _step(req, [tok])
        self.assertFalse(req.finished())
        _step(req, [70, 71])
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)

    def test_stop_prefix_holdback_inactive_in_reasoning(self):
        # Streaming holds text back while the tail could start a stop string;
        # inside reasoning no stop can fire, so nothing should be held.
        req = _make_req([], stop=["XY"], require_reasoning=True)
        _step(req, [10, 70])
        self.assertFalse(req.check_match_stop_str_prefix())
        _step(req, [THINK_END_ID, 70])
        self.assertTrue(req.check_match_stop_str_prefix())

    def test_self_opened_reasoning_is_skipped(self):
        # A model that opens the reasoning itself: the gate starts with the tag.
        req = _make_req([], stop=["STOP"])
        _step(req, [THINK_START_ID], self_opened=True)
        _step(req, [10, STOP_ID], self_opened=True)
        self.assertFalse(req.finished())
        _step(req, [THINK_END_ID, 20, STOP_ID], self_opened=True)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)
        self.assertEqual(req.finished_reason.offset_from_end, 4)

    def test_output_without_start_tag_keeps_stop(self):
        # A self-opening model that answers directly has no reasoning to skip.
        req = _make_req([], stop=["STOP"])
        _step(req, [10, STOP_ID], self_opened=True)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 2)
        self.assertIsNone(req.finished_reason.offset_from_end)

    def test_untracked_reasoning_keeps_stop(self):
        # require_reasoning without a think-end marker to track (it could not be
        # encoded): the reasoning never ends, so stop strings must stay active.
        req = self._req()
        req.output_ids.extend([10, STOP_ID])
        req.update_finish_state(2)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 2)

    def test_no_offset_without_reasoning(self):
        # Requests without a reasoning section keep the plain finish reason.
        req = _make_req([10, 11, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertIsNone(req.finished_reason.offset_from_end)
        self.assertEqual(
            req.finished_reason.to_json(), {"type": "stop", "matched": "STOP"}
        )


if __name__ == "__main__":
    unittest.main()
