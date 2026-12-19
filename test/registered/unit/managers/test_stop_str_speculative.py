"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
a fake tokenizer; pure CPU. Each test guards a distinct branch of
`_check_str_based_finish`."""

import unittest
from array import array

from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

# Token id -> decoded text; decode() concatenates. Distinct symbols so no
# accidental cross-matches (10-39 are lowercase letters).
STOP_ID = 1
EOS_ID = 2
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
    72: "YX",
}

# "STOP" (index 3) sits 6 tokens back: outside the old (stop_str_max_len + 1)
# window, inside the one widened by new_accepted_len.
MIDCHUNK = [10, 11, 12, STOP_ID, 20, 21, 22, 23, 24]


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


class _ByteTokenizer(_FakeTokenizer):
    def decode(self, ids):
        token_bytes = {
            80: b"\xe4\xb8",
            81: b"\xad",
            82: b"!",
            83: b"\xef\xbf\xbd",
        }
        return b"".join(token_bytes[int(i)] for i in ids).decode("utf-8", "replace")


class _MockTokenizerForNormalize:
    """Mock tokenizer for normalize() - returns char-count as token list."""

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))  # One "token" per character


def _make_req(output_ids, stop=None, stop_regex=None, eos_token_ids=frozenset()):
    sp = SamplingParams(max_new_tokens=1000, stop=stop, stop_regex=stop_regex)
    sp.normalize(tokenizer=_MockTokenizerForNormalize())  # char-based stop_str_max_len
    req = Req(
        rid="t",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids=eos_token_ids,
        vocab_size=10_000,
    )
    req.tokenizer = _FakeTokenizer()
    req.output_ids = array("q", output_ids)
    return req


class TestStopStrSpeculative(CustomTestCase):
    def test_incomplete_utf8_does_not_match_replacement_character(self):
        """A temporary replacement character must not hide a later stop."""
        for ids in ([80, 81, 82], [80, 81, 82, 83]):
            with self.subTest(ids=ids):
                req = _make_req(ids, stop=["\ufffd", "!"])
                req.tokenizer = _ByteTokenizer()
                req.update_finish_state(new_accepted_len=len(ids))
                self.assertEqual(req.finished_reason.matched, "!")
                self.assertEqual(req.finished_len, 3)

    def test_real_replacement_character_still_matches(self):
        req = _make_req([83, 82], stop=["\ufffd", "!"])
        req.tokenizer = _ByteTokenizer()
        req.update_finish_state(new_accepted_len=2)
        self.assertEqual(req.finished_reason.matched, "\ufffd")
        self.assertEqual(req.finished_len, 1)

    def test_stop_miss_does_not_decode_prefixes(self):
        class CountingTokenizer(_FakeTokenizer):
            def __init__(self):
                self.decode_count = 0

            def decode(self, ids):
                self.decode_count += 1
                return super().decode(ids)

        req = _make_req([10, 11, 12, 20, 21, 22], stop=["STOP"])
        req.tokenizer = CountingTokenizer()
        req.update_finish_state(new_accepted_len=6)
        self.assertFalse(req.finished())
        self.assertEqual(req.tokenizer.decode_count, 1)

    def test_multiple_stop_strings_use_first_accepted_match(self):
        """A later configured stop must not hide an earlier stop in a spec chunk."""
        for stops in (["X", "Y"], ["Y", "X"]):
            with self.subTest(stops=stops):
                req = _make_req([71, 10, 70, 11], stop=stops)
                req.update_finish_state(new_accepted_len=4)
                self.assertEqual(req.finished_reason.matched, "Y")
                self.assertEqual(req.finished_len, 1)
                self.assertEqual(list(req.output_ids_through_stop), [71])

    def test_multiple_stop_strings_in_one_token(self):
        """Within one token the leftmost stop wins, regardless of list order."""
        req = _make_req([72], stop=["X", "Y"])
        req.update_finish_state()
        self.assertEqual(req.finished_reason.matched, "Y")
        self.assertEqual(req.finished_len, 1)

    def test_stop_first_completed_across_tokens(self):
        """A later-starting stop may complete before an overlapping longer stop."""
        req = _make_req([70, 71, 10, 11], stop=["XYk", "Y"])
        req.update_finish_state(new_accepted_len=4)
        self.assertEqual(req.finished_reason.matched, "Y")
        self.assertEqual(req.finished_len, 2)

    def test_multiple_stops_with_match_spanning_steps(self):
        """A stop spanning the previous and current steps beats a later stop."""
        req = _make_req([70, 71, 10, 11], stop=["k", "XY"])
        req.update_finish_state(new_accepted_len=3)
        self.assertEqual(req.finished_reason.matched, "XY")
        self.assertEqual(req.finished_len, 2)

    def test_stop_str_midchunk(self):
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
        req = _make_req([10, 11, 12, 20, 21, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)

    def test_stop_str_non_spec_single_token(self):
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
        req = _make_req([60, 61, 62], stop=["X"], stop_regex=[r"[.!?]\s*$"])
        req.update_finish_state(new_accepted_len=3)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"[.!?]\s*$")
        self.assertEqual(req.finished_len, 2)


if __name__ == "__main__":
    unittest.main()
