"""Unit test for DetokenizerManager.trim_matched_stop.

Under speculative decoding the output handed to trim_matched_stop may carry
content after the matched stop. With no_stop_trim the stop string must be kept
but the trailing over-generation still dropped (`output[:end]`); without it the
stop is removed (`output[:pos]`). Pure CPU: calls the method with a stub self,
so no DetokenizerManager.__init__ / IPC / tokenizer."""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GPT_OSS_CALL_TOKEN = 200012


def _trim(
    output,
    matched,
    no_stop_trim,
    *,
    gpt_oss=False,
    tool_close=(),
    offset_from_end=None,
):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=gpt_oss, tool_close_token_ids=frozenset(tool_close)
    )
    finished_reason = None if matched is None else {"matched": matched}
    if offset_from_end is not None:
        finished_reason["matched_offset_from_end"] = offset_from_end
    return DetokenizerManager.trim_matched_stop(
        stub, output, finished_reason, no_stop_trim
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

    def test_str_first_occurrence_within_last_token(self):
        # One token can hold the stop string twice ("\n\n\n\n" is a single token
        # in the Qwen vocab): the first occurrence is the hit.
        self.assertEqual(
            _trim("The answer is 42\n\n\n\n", "\n\n", False), "The answer is 42"
        )

    def test_str_reasoning_quote_trims_at_reported_hit(self):
        # The reasoning quotes the stop string; the scheduler reports where the
        # occurrence that ended the request starts, so the answer survives.
        output = 'think "Question" </think>ans\n\nQuestion: A'
        offset = len("Question: A")
        self.assertEqual(
            _trim(output, "Question", False, offset_from_end=offset),
            'think "Question" </think>ans\n\n',
        )
        self.assertEqual(
            _trim(output, "Question", True, offset_from_end=offset),
            'think "Question" </think>ans\n\nQuestion',
        )

    def test_str_reported_offset_must_point_at_stop(self):
        # A reported position that does not hold the stop string falls back to
        # the first occurrence.
        output = 'think "Question" </think>ans\n\nQuestion: A'
        self.assertEqual(_trim(output, "Question", False, offset_from_end=3), 'think "')
        self.assertEqual(
            _trim(output, "Question", False, offset_from_end=len(output) + 1),
            'think "',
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


if __name__ == "__main__":
    unittest.main()
