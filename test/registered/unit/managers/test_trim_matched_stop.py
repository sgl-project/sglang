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

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

GPT_OSS_CALL_TOKEN = 200012


def _trim(
    output, matched, no_stop_trim, *, gpt_oss=False, tool_close=(), answer_start=0
):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=gpt_oss, tool_close_token_ids=frozenset(tool_close)
    )
    finished_reason = None if matched is None else {"matched": matched}
    return DetokenizerManager.trim_matched_stop(
        stub, output, finished_reason, no_stop_trim, answer_start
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

    def test_str_quoted_in_reasoning_trims_at_answer_hit(self):
        # The reasoning section quotes the stop string; the hit that ended the
        # request is the first occurrence in the answer, so the answer survives.
        text = 'think "Question" </think>ans\n\nQuestion: A'
        self.assertEqual(
            _trim(text, "Question", False, answer_start=text.index("ans")),
            'think "Question" </think>ans\n\n',
        )

    def test_str_repeated_in_final_token_trims_at_first(self):
        # Qwen token ".\n\n" (id 382) holds stop "\n" twice; trim at the first.
        self.assertEqual(_trim("Hello.\n\n", "\n", False), "Hello.")
        self.assertEqual(_trim("Hello.\n\n", "\n", True), "Hello.\n")
        # Qwen tokens "\n\n\n\n" (1022) and "\n\n\n" (1406) hold stop "\n\n".
        for tail in ("\n\n\n\n", "\n\n\n"):
            self.assertEqual(
                _trim("The answer is 42" + tail, "\n\n", False), "The answer is 42"
            )

    def test_str_hit_inside_self_opened_reasoning_falls_back(self):
        # Self-opened reasoning has no stop exemption: answer_start can sit past
        # the hit, so search the whole text.
        self.assertEqual(_trim("abSTOP", "STOP", False, answer_start=6), "ab")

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
