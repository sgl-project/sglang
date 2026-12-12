"""Unit test for DetokenizerManager.trim_matched_stop.

The scheduler already truncates `output_ids` to `finished_len`, and
`_locate_str_stop_finished_len` finds that length by scanning growing token
prefixes, so it stops at the first complete hit — which means the hit ENDS
inside the last token's text. Anchoring the trim on `find` over the whole string
breaks when reasoning is enabled (the decoded text concatenates thinking and
answer, and the model may quote the stop string while planning); anchoring on
`rfind` overshoots when the last token's own text holds the stop more than once
(`"\n\n"` token with stop `"\n"`) or when two hits inside it are separated by
other text (`"here"` with stop `"e"`).

The trim therefore bounds the search to the region that can hold the real hit: a
match ending in the last token starts at most `len(matched) - 1` characters
before it. `last_token_text_len` supplies that token's own text length, and
`find` inside the window takes the first hit, matching the scheduler's
growing-prefix scan. Same rule as `_cut_at_stop_string` in
`parser/deepseek_recipe_output.py` and `parser/inkling_output.py`.

With no_stop_trim the stop string is kept but the trailing over-generation still
dropped (`output[:end]`); without it the stop is removed (`output[:pos]`). Pure
CPU: the method is called with a stub self, so no DetokenizerManager.__init__ /
IPC / tokenizer.
"""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import (
    DetokenizeHeader,
    DetokenizeState,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

GPT_OSS_CALL_TOKEN = 200012


def _trim(
    output,
    matched,
    no_stop_trim,
    *,
    gpt_oss=False,
    tool_close=(),
    last_token_text_len=None,
):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=gpt_oss, tool_close_token_ids=frozenset(tool_close)
    )
    finished_reason = None if matched is None else {"matched": matched}
    return DetokenizerManager.trim_matched_stop(
        stub,
        output,
        finished_reason,
        no_stop_trim,
        last_token_text_len=last_token_text_len,
    )


class TestTrimMatchedStop(unittest.TestCase):
    def test_no_matched_returns_output(self):
        stub = SimpleNamespace(is_tool_call_parser_gpt_oss=False)
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(stub, "abc", {}, False), "abc"
        )

    # --- stop string ---
    def test_str_trim_removes_stop(self):
        # no_stop_trim=False: drop the stop string and anything after it.
        self.assertEqual(_trim("ans\n\nQuestion: A", "Question", False), "ans\n\n")

    def test_str_no_trim_keeps_stop_but_drops_trailing(self):
        # no_stop_trim=True: keep through the stop, drop the over-generated tail.
        self.assertEqual(
            _trim("ans\n\nQuestion: A", "Question", True), "ans\n\nQuestion"
        )

    def test_str_trim_keeps_the_answer_when_thinking_quotes_the_stop(self):
        # The model quotes the stop string while planning, then ends the answer
        # with it. The real hit is the one in the answer: the window starts
        # `len(stop)-1` chars before the final token ("jingcai!").
        out = "<think>end with fei chang jingcai, ok</think>fei chang jingcai!"
        self.assertEqual(
            _trim(out, "jingcai", False, last_token_text_len=len("jingcai!")),
            "<think>end with fei chang jingcai, ok</think>fei chang ",
        )
        self.assertEqual(
            _trim(out, "jingcai", True, last_token_text_len=len("jingcai!")),
            "<think>end with fei chang jingcai, ok</think>fei chang jingcai",
        )

    # --- several hits inside one token ---
    def test_str_trim_takes_first_hit_in_a_multi_hit_token(self):
        # A token whose text is "\n\n" (Qwen and Llama-3 both have one) with
        # stop "\n": the scheduler's growing-prefix scan stops at the first of
        # the two, so anchoring on the last occurrence leaks a newline.
        self.assertEqual(
            _trim("answer\n\n", "\n", False, last_token_text_len=2), "answer"
        )
        self.assertEqual(
            _trim("answer\n\n", "\n", True, last_token_text_len=2), "answer\n"
        )
        self.assertEqual(
            _trim("answer\n\n\n\n", "\n", False, last_token_text_len=4), "answer"
        )

    def test_str_trim_self_overlapping_stop(self):
        # Self-overlapping stop: token "aaa" with stop "aa".
        self.assertEqual(
            _trim("answeraaa", "aa", False, last_token_text_len=3), "answer"
        )
        self.assertEqual(
            _trim("answeraaa", "aa", True, last_token_text_len=3), "answeraa"
        )
        self.assertEqual(_trim("xababab", "ab", False, last_token_text_len=6), "x")

    def test_str_trim_hits_separated_inside_one_token(self):
        # Two hits inside one token with other text between them: the first one
        # is the hit the scheduler saw, so a plain walk-back to the last one
        # would overshoot ('her' instead of 'h').
        self.assertEqual(_trim("here", "e", False, last_token_text_len=4), "h")
        self.assertEqual(_trim("here", "e", True, last_token_text_len=4), "he")
        self.assertEqual(_trim("aba", "a", False, last_token_text_len=3), "")
        self.assertEqual(_trim("aXa", "a", False, last_token_text_len=3), "")

    def test_str_trim_hit_starts_before_the_last_token(self):
        # The hit may begin in the previous token and end inside the last one.
        self.assertEqual(_trim("ab\n", "b\n", False, last_token_text_len=1), "a")
        self.assertEqual(_trim("ab\n", "b\n", True, last_token_text_len=1), "ab\n")

    # --- degenerate requests ---
    def test_empty_stop_string_trims_to_empty(self):
        # `"stop": [""]` reaches here: normalize keeps it and `"" in tail_str`
        # matches immediately. `find` answers 0, so the result is "", and the
        # window arithmetic must not loop over `rfind("", 0, -1)`.
        self.assertEqual(_trim("answer", "", False), "")
        self.assertEqual(_trim("answer", "", True), "")
        self.assertEqual(_trim("", "", False), "")
        self.assertEqual(_trim("", "", True), "")

    def test_empty_output_with_a_real_stop_is_left_alone(self):
        self.assertEqual(_trim("", "STOP", False, last_token_text_len=0), "")

    # --- callers that cannot supply the boundary ---
    def test_without_last_token_text_len_falls_back_to_first_occurrence(self):
        self.assertEqual(
            _trim("<think>q jingcai p</think>fei chang jingcai!", "jingcai", False),
            "<think>q ",
        )

    # --- stop token ---
    def test_token_trim_drops_last(self):
        self.assertEqual(_trim([1, 2, 3], 3, False), [1, 2])

    def test_token_zero_is_a_stop_token(self):
        # Token id 0 is falsy; the guard checks `matched is None`, not truthiness.
        self.assertEqual(_trim([123, 0], 0, False), [123])
        self.assertEqual(_trim([123, 0], 0, True), [123, 0])

    def test_matched_none_inside_a_finished_reason_returns_output(self):
        stub = SimpleNamespace(is_tool_call_parser_gpt_oss=False)
        trimmed = DetokenizerManager.trim_matched_stop(
            stub, [123, 0], {"type": "stop", "matched": None}, False
        )
        self.assertEqual(trimmed, [123, 0])

    def test_token_tool_close_kept(self):
        self.assertEqual(_trim([1, 2, 3], 3, False, tool_close=[3]), [1, 2, 3])
        self.assertEqual(_trim([1, 2, 4], 4, False, tool_close=[3]), [1, 2])

    def test_str_matched_with_token_list_is_left_alone(self):
        # Beam search hands token ids with a string `matched`; neither branch
        # applies, so the ids pass through untrimmed (pre-existing behaviour).
        self.assertEqual(_trim([1, 2, 3], "STOP", False), [1, 2, 3])


class TestTrimThroughDetokenizeState(unittest.TestCase):
    """Drive the real `DetokenizeState.step` so the trim is exercised the way
    production calls it: a final chunk of several tokens, with the boundary taken
    from the last token's own text."""

    def _state(self, *, no_stop_trim):
        header = DetokenizeHeader(
            prompt_tail_ids=[],
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=no_stop_trim,
            http_worker_ipc=None,
        )
        return DetokenizeState.from_header(header=header, vocab_size=10_000)

    def _finish(self, state, committed, chunk, matched, last_token_text_len):
        """Finish the request: `committed` was already sent, `chunk` is the text
        of the tokens delivered by this final step."""
        state.append_decoded_text(committed)
        stub = SimpleNamespace(
            is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
        )
        return state.step(
            read_text=committed + chunk,
            surr_text=committed,
            finished_reason={"type": "stop", "matched": matched},
            trim_matched_stop=DetokenizerManager.trim_matched_stop.__get__(stub),
            last_token_text_len=last_token_text_len,
        )

    def test_multi_token_chunk_with_quote_and_real_hit(self):
        committed = "<think>the user asked hello, I should answer and quote jingcai"
        chunk = " while planning</think>fei chang jingcai!"
        # the final token is "jingcai!"
        for no_stop_trim, want in (
            (False, committed + " while planning</think>fei chang "),
            (True, committed + " while planning</think>fei chang jingcai"),
        ):
            with self.subTest(no_stop_trim=no_stop_trim):
                got = self._finish(
                    self._state(no_stop_trim=no_stop_trim),
                    committed,
                    chunk,
                    "jingcai",
                    len("jingcai!"),
                )
                self.assertEqual(got, want)

    def test_multi_token_chunk_ending_in_a_multi_hit_token(self):
        # The final token's text is "\n\n": the scheduler stopped at the first of
        # the two newlines, so only one trailing newline is dropped.
        committed = "<think>plan a line\nthen stop"
        chunk = "</think>answer\n\n"
        got = self._finish(self._state(no_stop_trim=False), committed, chunk, "\n", 2)
        self.assertEqual(got, committed + "</think>answer")

    def test_empty_stop_through_step_does_not_stall(self):
        got = self._finish(self._state(no_stop_trim=False), "", "", "", 0)
        self.assertEqual(got, "")


if __name__ == "__main__":
    unittest.main()
