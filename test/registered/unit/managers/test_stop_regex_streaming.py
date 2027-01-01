"""Streaming must not expose text that may become part of a stop regex match."""

import unittest
from array import array
from itertools import product

from test_output_streamer_customized_info import _accumulator

from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import DetokenizeState
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PIECES = {
    1: '{"ok":true}',
    2: "\nEND OF",
    3: " OUTPUT",
    4: "12",
    5: "ab",
    6: "[",
    7: "1",
}


class _Tokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def encode(self, text, add_special_tokens=False):
        assert text == _PIECES[2] + _PIECES[3]
        return [2, 3]

    def decode(self, ids):
        return "".join(_PIECES[token_id] for token_id in ids)


def _generate(option, stream):
    tokenizer = _Tokenizer()
    params = SamplingParams(no_stop_trim=False, **{option: _PIECES[2] + _PIECES[3]})
    params.normalize(tokenizer)
    req = Req("repro", "", array("q"), params, stream=stream)
    req.tokenizer = tokenizer
    trim = object.__new__(DetokenizerManager).trim_matched_stop
    state = None
    chunks = []

    for token_id in (1, 2, 3):
        req.output_ids.append(token_id)
        req.update_finish_state()
        out = _accumulator()
        out.default_force_stream_interval = 100
        out.accept(req=req)
        if not out.rids:
            continue
        if state is None:
            state = DetokenizeState.from_header(
                header=out.detokenize_headers[0], vocab_size=None
            )
        state.append_row(
            rid=req.rid,
            output_ids=out.output_ids_flat.tolist(),
            completion_tokens=out.completion_tokens[0],
            is_beam=False,
            vocab_size=None,
        )
        reason = out.finished_reasons[0]
        read_ids, surr_ids = state.decode_inputs(
            finished_reason=reason, trim_matched_stop=trim
        )
        chunks.append(
            state.step(
                read_text=tokenizer.decode(read_ids),
                surr_text=tokenizer.decode(surr_ids),
                finished_reason=reason,
                trim_matched_stop=trim,
            )
        )
    return "".join(chunks)


class TestStopRegexStreaming(CustomTestCase):
    def test_multi_token_stop_is_trimmed_from_combined_stream(self):
        """A stop regex split across tokens must not leak its earlier chunks."""
        for option, stream in product(("stop", "stop_regex"), (False, True)):
            with self.subTest(option=option, stream=stream):
                self.assertEqual(_generate(option, stream), '{"ok":true}')

    def test_nonmatching_text_is_not_held(self):
        """A zero-length partial match at end-of-text must not delay output."""
        params = SamplingParams(stop_regex=_PIECES[2] + _PIECES[3])
        params.normalize(_Tokenizer())
        req = Req("repro", "", array("q"), params, stream=True)
        req.tokenizer = _Tokenizer()
        req.output_ids.append(1)
        self.assertFalse(req.check_match_stop_str_prefix())

    def test_quantified_regex_partial_suffix_is_held(self):
        """A suffix that can still complete a regex quantifier must stay buffered."""
        params = SamplingParams(stop_regex=r"\d{4}")
        params.normalize(_Tokenizer())
        req = Req("repro", "", array("q"), params, stream=True)
        req.tokenizer = _Tokenizer()
        req.output_ids.append(4)
        self.assertTrue(req.check_match_stop_str_prefix())

        req.output_ids.append(5)
        self.assertFalse(req.check_match_stop_str_prefix())

    def test_nested_class_uses_stdlib_regex_semantics(self):
        """A nested-class opener is held only while stdlib re can complete it."""
        params = SamplingParams(stop_regex=r"[[:alpha:]]")
        params.normalize(_Tokenizer())
        req = Req("repro", "", array("q"), params, stream=True)
        req.tokenizer = _Tokenizer()
        req.output_ids.append(6)
        self.assertTrue(req.check_match_stop_str_prefix())

        req.output_ids.append(7)
        self.assertFalse(req.check_match_stop_str_prefix())


if __name__ == "__main__":
    unittest.main()
