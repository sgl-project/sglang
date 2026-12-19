"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
a fake tokenizer; pure CPU. Each test guards a distinct branch of
`_locate_str_stop_finished_len` / `_check_str_based_finish`."""

import unittest
from array import array

from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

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


def _make_byte_fallback_tokenizer():
    # Llama-2 style: characters outside the vocab are emitted as <0xNN> tokens.
    vocab = {f"<0x{b:02X}>": b for b in range(256)}
    for piece in ["Sure", ":", "U", "s", "e", "r", "Us", "Use", "User"]:
        vocab[piece] = len(vocab)
    # Merges so that a stop string such as "\nUser:" encodes to 3 tokens.
    merges = [("U", "s"), ("Us", "e"), ("Use", "r")]
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=True))
    tokenizer.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    hf_tokenizer.additional_stop_token_ids = None
    return hf_tokenizer, vocab


class TestStopStrAfterByteFallbackChar(CustomTestCase):
    """A stop string that starts with a newline (byte token <0x0A>) right after
    a character written as byte tokens (an emoji) must finish the request on its
    last token and be held back from streaming, even when the decode window
    starts in the middle of that character."""

    def setUp(self):
        self.tokenizer, self.vocab = _make_byte_fallback_tokenizer()

    def _encode(self, text_after_emoji):
        # "Sure", then 4 byte tokens for the emoji, then the given text.
        ids = [self.vocab["Sure"]] + list("\U0001f600".encode())
        for piece in text_after_emoji:
            ids += [self.vocab[piece]] if piece in self.vocab else list(piece.encode())
        return ids

    def _make_req(self, stop, output_ids):
        sp = SamplingParams(max_new_tokens=1000, stop=stop)
        sp.normalize(tokenizer=self.tokenizer)
        req = Req(
            rid="t",
            origin_input_text="",
            origin_input_ids=array("q", [0]),
            sampling_params=sp,
            vocab_size=len(self.tokenizer),
        )
        req.tokenizer = self.tokenizer
        req.output_ids = array("q", output_ids)
        return req

    def _steps_and_finished_len(self, stop, ids):
        req = self._make_req(stop, [])
        for token_id in ids:
            req.output_ids.append(token_id)
            req.update_finish_state(new_accepted_len=1)
            if req.finished():
                return len(req.output_ids), req.finished_len
        return None

    def test_stop_finishes_on_its_last_token(self):
        ids = self._encode(["\n", "\n", "User", ":"])
        self.assertEqual(self._steps_and_finished_len(["\n\n"], ids), (7, 7))

    def test_stop_is_not_missed(self):
        ids = self._encode(["\n", "User", ":"])
        self.assertEqual(self._steps_and_finished_len(["\nUser:"], ids), (8, 8))

    def test_stop_prefix_is_held_back_from_streaming(self):
        req = self._make_req(["\n\n"], self._encode(["\n"]))
        self.assertTrue(req.check_match_stop_str_prefix())

    def test_stop_in_multi_token_step(self):
        # One step accepts "\n", "\n" and "User".
        req = self._make_req(["\n\n"], self._encode(["\n", "\n", "User"]))
        req.update_finish_state(new_accepted_len=3)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 7)

    def test_window_is_not_widened_when_output_ends_mid_character(self):
        # The last token is the first byte of a second emoji, so the byte run
        # is cut at the end and widening the start cannot help.
        ids = self._encode([]) + list("\U0001f600".encode())[:1]
        req = self._make_req(["\n\n"], ids)
        self.assertEqual(
            req._decode_stop_match_tail(new_accepted_len=1)[0],
            req._stop_match_tail_len(new_accepted_len=1),
        )


if __name__ == "__main__":
    unittest.main()
