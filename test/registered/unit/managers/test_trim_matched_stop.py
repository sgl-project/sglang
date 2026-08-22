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
APERTUS_TOOLS_SUFFIX_TOKEN = 72


def _trim(
    output, matched, no_stop_trim, *, gpt_oss=False, apertus2509=False, tool_close=()
):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=gpt_oss,
        is_tool_call_parser_apertus2509=apertus2509,
        tool_close_token_ids=frozenset(tool_close),
    )
    finished_reason = None if matched is None else {"matched": matched}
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

    def test_token_apertus_tools_suffix_kept(self):
        # Apertus tools suffix is also an eos; keep it for the tool-call parser.
        self.assertEqual(
            _trim(
                [1, 2, APERTUS_TOOLS_SUFFIX_TOKEN],
                APERTUS_TOOLS_SUFFIX_TOKEN,
                False,
                apertus2509=True,
            ),
            [1, 2, APERTUS_TOOLS_SUFFIX_TOKEN],
        )

    # --- tail-anchored trim & regex matched_text ---
    def test_tail_anchored_stop_preserves_reasoning_quote(self):
        stub = SimpleNamespace(
            is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
        )
        fr = {"type": "stop", "matched": "STOP", "_trim_suffix_len": 0}
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(
                stub, "quote STOP</think>abcSTOP", fr, False
            ),
            "quote STOP</think>abc",
        )
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(
                stub, "quote STOP</think>abcSTOP", fr, True
            ),
            "quote STOP</think>abcSTOP",
        )

    def test_regex_trim_uses_matched_text_not_pattern_source(self):
        stub = SimpleNamespace(
            is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
        )
        fr = {
            "type": "stop",
            "matched": r"^E[0-9]",
            "_trim_str": "E7",
            "_trim_suffix_len": 0,
        }
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(
                stub, "quote ^E[0-9]</think>abcE7", fr, False
            ),
            "quote ^E[0-9]</think>abc",
        )

    def test_zero_width_regex_match_trims_trailing_suffix(self):
        stub = SimpleNamespace(
            is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
        )
        # `a?` matches zero-width before generated `b` (suffix_len=1) -> trim `b`.
        fr = {"type": "stop", "matched": "a?", "_trim_str": "", "_trim_suffix_len": 1}
        self.assertEqual(DetokenizerManager.trim_matched_stop(stub, "b", fr, False), "")
        self.assertEqual(DetokenizerManager.trim_matched_stop(stub, "b", fr, True), "")
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(stub, "xb", fr, False), "x"
        )
        # Zero-width match at end of text (suffix_len=0) keeps full prefix.
        fr_end = {
            "type": "stop",
            "matched": "$",
            "_trim_str": "",
            "_trim_suffix_len": 0,
        }
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(stub, "abc", fr_end, False), "abc"
        )
        # Underflow (suffix_len > len(output)) and unanchored empty stop stay no-ops.
        fr_over = {
            "type": "stop",
            "matched": "a?",
            "_trim_str": "",
            "_trim_suffix_len": 5,
        }
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(stub, "b", fr_over, False), "b"
        )
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(
                stub, "abc", {"type": "stop", "matched": ""}, False
            ),
            "abc",
        )


if __name__ == "__main__":
    unittest.main()
