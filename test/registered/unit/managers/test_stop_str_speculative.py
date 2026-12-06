"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
fake and native ByteLevel tokenizers; pure CPU. Each test guards a distinct branch of
`_locate_str_stop_finished_len` / `_check_str_based_finish`."""

import re
import sys
import unittest
from array import array
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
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
    80: "S",
    81: "T",
    82: "O",
    83: "P",
    84: "\n",
    85: " ",
    86: "é",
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


def _byte_level_tokenizer():
    vocab = {token: i for i, token in enumerate(pre_tokenizers.ByteLevel.alphabet())}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, clean_up_tokenization_spaces=False
    )
    tokenizer.additional_stop_token_ids = None
    return tokenizer


class TestStopStrSpeculative(CustomTestCase):
    def _assert_stop_matches_full_prefix(
        self, pattern, output_ids, num_accept, tokenizer=None
    ):
        req = _make_req([], stop_regex=[pattern])
        if tokenizer is not None:
            req.tokenizer = tokenizer
        expected_len = next(
            (
                end
                for end in range(1, len(output_ids) + 1)
                if re.search(pattern, req.tokenizer.decode(output_ids[:end]))
            ),
            None,
        )
        for start in range(0, len(output_ids), num_accept):
            tokens = output_ids[start : start + num_accept]
            req.output_ids.extend(tokens)
            req.update_finish_state(new_accepted_len=len(tokens))
            self.assertEqual(
                req.finished(),
                expected_len is not None and expected_len <= len(req.output_ids),
            )
            if req.finished():
                self.assertEqual(req.finished_len, expected_len)
                break

    def test_stop_regex_matches_full_prefix_semantics(self):
        """Cropping must neither invent nor lose assertion matches or stop positions."""
        stop = [80, 81, 82, 83]
        cases = [
            (r"^STOP", [60] * 6 + stop + [60] * 2, 1),
            (r"\ASTOP", [60] * 6 + stop + [60] * 2, 2),
            (r"(?m)^STOP", [60] * 6 + stop + [60] * 2, 1),
            (r"\bSTOP", [60] * 6 + stop + [60] * 2, 2),
            # An end-anchored stop can match only at an intermediate prefix
            # ending at an empty token, so the final chunk alone is not enough.
            (r"^STOP$", [60] * 6 + stop + [EOS_ID, 60], 2),
            (r"\bSTOP", [60] * 6 + [EOS_ID] * 8 + stop, 1),
            (r"\bSTOP", [86] * 6 + stop + [60] * 2, 1),
            (r"^STOP", stop + [60], 5),
            (r"\ASTOP", [EOS_ID] * 8 + stop + [60], 5),
            (r"(?m)^STOP", [60] * 6 + [84] + stop + [60], 4),
            (r"\bSTOP", [60] * 6 + [85] + [EOS_ID] * 8 + stop + [60], 4),
            (r"\BSTOP", [60] * 6 + [EOS_ID] * 8 + stop + [60], 1),
            (r"(?a:\bSTOP)", [86] * 6 + stop + [60], 4),
            (r"\bSTOP\Z", [60] * 6 + [85] + stop + [60], 5),
            (r"(?:\bSTOP|END)", [60] * 12 + stop + [60], 2),
            (r"(?:\bSTOP){1}", [60] * 12 + stop + [60], 2),
        ]
        if sys.version_info >= (3, 11):
            cases.append((r"(?>\bSTOP)", [60] * 12 + stop + [60], 2))
        for pattern, output_ids, num_accept in cases:
            with self.subTest(pattern=pattern, num_accept=num_accept):
                self._assert_stop_matches_full_prefix(pattern, output_ids, num_accept)

    def test_stop_regex_context_with_split_utf8(self):
        """A window cut inside a Unicode letter must not invent a word boundary."""
        tokenizer = _byte_level_tokenizer()
        for text in ("a" * 12 + "𐐀STOPx", "a" * 12 + "😀STOPx"):
            for pattern in (r"\bSTOP", r"\BSTOP", r"(?a:\bSTOP)"):
                for num_accept in (1, 3):
                    with self.subTest(
                        text=text, pattern=pattern, num_accept=num_accept
                    ):
                        self._assert_stop_matches_full_prefix(
                            pattern,
                            tokenizer.encode(text, add_special_tokens=False),
                            num_accept,
                            tokenizer,
                        )

    def test_bounded_stop_regex_decode_cost(self):
        """A fixed-width stop must not decode a growing ASCII output history."""

        tokenizer = _byte_level_tokenizer()
        token = tokenizer.encode("a", add_special_tokens=False)[0]
        for length in (1024, 4096, 16384, 65536):
            for pattern in (r"^STOP", r"\bSTOP"):
                with self.subTest(length=length, pattern=pattern):
                    req = _make_req([token] * length, stop_regex=[pattern])
                    req.sampling_params.max_new_tokens = length + 1
                    req.tokenizer = tokenizer
                    req.update_finish_state()
                    with patch.object(
                        tokenizer, "decode", wraps=tokenizer.decode
                    ) as decode:
                        req.update_finish_state()
                    self.assertFalse(req.finished())
                    self.assertLessEqual(
                        sum(len(call.args[0]) for call in decode.call_args_list), 64
                    )

    def test_stop_regex_nonlocal_decoder_fallback(self):
        """A local suffix can retain characters removed by full-history decoding."""
        tokenizer = _byte_level_tokenizer()
        wrapped = _byte_level_tokenizer()
        decode = wrapped.decode
        wrapped.decode = lambda ids: decode(ids).replace("a" * 10, "")
        tokenizer.backend_tokenizer.decoder = decoders.Sequence(
            [decoders.ByteLevel(), decoders.Replace("a" * 10, "")]
        )
        for name, tokenizer in (("sequence", tokenizer), ("wrapper", wrapped)):
            ids = tokenizer.encode("a" * 20 + "STOPx", add_special_tokens=False)
            for pattern in (r"\bSTOP", r"\bSTOP\Z", r"aSTOP"):
                for num_accept in (1, 5):
                    with self.subTest(
                        decoder=name, pattern=pattern, num_accept=num_accept
                    ):
                        self._assert_stop_matches_full_prefix(
                            pattern, ids, num_accept, tokenizer
                        )

    def test_stop_regex_unbounded_width(self):
        """Unbounded matches retain history, including the true output start."""
        tokenizer = _byte_level_tokenizer()
        for prefix in ("", "b"):
            ids = tokenizer.encode(
                prefix + "a" * 64 + "STOPx", add_special_tokens=False
            )
            for num_accept in (1, 5):
                with self.subTest(prefix=prefix, num_accept=num_accept):
                    self._assert_stop_matches_full_prefix(
                        r"^a*STOP", ids, num_accept, tokenizer
                    )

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


if __name__ == "__main__":
    unittest.main()
