"""Unit tests for muse_glimmer_format helpers — no server, no model loading.

These functions decide, while a Muse Glimmer stream is still arriving, whether
to emit text now or hold it back because it might still become a channel header
or ATEM marker. A wrong True/False here either leaks markup into assistant
content or swallows real text until the next chunk (which may never come).
"""

from sglang.srt.function_call.muse_glimmer_format import (
    EOM,
    EOT,
    FUNCTION_CALLS_OPEN,
    INVOKE_OPEN,
    MAX_CHANNEL_MARKER,
    MAX_MARKER,
    MESSAGE,
    START,
    could_start_header,
    partial_marker_len,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CHANNEL_MARKERS = (MESSAGE, EOM, EOT, START)
_HELD_BACK_MARKERS = (MESSAGE, EOM, EOT, START, FUNCTION_CALLS_OPEN, INVOKE_OPEN)


class TestPartialMarkerLen(CustomTestCase):
    def test_complete_max_len_marker_is_not_held_back(self):
        # k only goes up to max_len-1, so a finished marker whose length
        # equals max_len cannot be treated as a partial suffix.
        self.assertEqual(len(MESSAGE), MAX_CHANNEL_MARKER)
        self.assertEqual(
            partial_marker_len(MESSAGE, _CHANNEL_MARKERS, MAX_CHANNEL_MARKER),
            0,
        )

    def test_complete_shorter_marker_is_held_until_more_text(self):
        # EOM/EOT/START are shorter than MAX_CHANNEL_MARKER, so a buffer
        # that ends on the finished token is still a prefix of itself.
        # The next non-marker characters release it (see below).
        for marker in (EOM, EOT, START):
            with self.subTest(marker=marker):
                self.assertLess(len(marker), MAX_CHANNEL_MARKER)
                self.assertEqual(
                    partial_marker_len(marker, _CHANNEL_MARKERS, MAX_CHANNEL_MARKER),
                    len(marker),
                )

    def test_holds_back_the_longest_matching_suffix(self):
        text = "Sure.<|mess"
        held = partial_marker_len(text, _CHANNEL_MARKERS, MAX_CHANNEL_MARKER)
        self.assertEqual(held, len("<|mess"))
        self.assertTrue(MESSAGE.startswith(text[-held:]))

    def test_lookalike_suffix_is_not_held(self):
        # "<|eox" cannot grow into EOM, EOT, MESSAGE, or START.
        self.assertEqual(
            partial_marker_len("done<|eox", _CHANNEL_MARKERS, MAX_CHANNEL_MARKER),
            0,
        )

    def test_partial_function_calls_open_uses_max_marker(self):
        prefix = FUNCTION_CALLS_OPEN[:-1]  # missing the closing '>'
        held = partial_marker_len("hi" + prefix, _HELD_BACK_MARKERS, MAX_MARKER)
        self.assertEqual(held, len(prefix))

    def test_held_length_never_reaches_max_len(self):
        # A complete marker of length max_len must not be treated as partial.
        self.assertEqual(
            partial_marker_len(FUNCTION_CALLS_OPEN, _HELD_BACK_MARKERS, MAX_MARKER),
            0,
        )


class TestCouldStartHeader(CustomTestCase):
    def test_partial_message_marker_after_recipient_is_accepted(self):
        self.assertTrue(could_start_header("to=functions.get_weather<|mess"))

    def test_unrelated_text_cannot_start_a_header(self):
        self.assertFalse(could_start_header("hello"))
        self.assertFalse(could_start_header("Sure, let me check."))

    def test_whitespace_in_recipient_is_rejected(self):
        # A space means this is prose, not `to=<recipient><|message|>`.
        self.assertFalse(could_start_header("to=foo bar"))
        self.assertFalse(could_start_header("to= functions.get_weather"))

    def test_wrong_angle_marker_cannot_become_message(self):
        self.assertFalse(could_start_header("to=foo<|eom"))
        self.assertFalse(could_start_header("to=foo<x"))

    def test_prose_quoting_message_marker_is_rejected(self):
        # Whitespace before a later <|message|> means prose, even though the
        # marker is present (regression for #57232).
        self.assertFalse(
            could_start_header(
                "to=user is a recipient. <|message|> precedes "
                "<atem:function_calls> syntax."
            )
        )
        self.assertFalse(could_start_header("to=foo bar<|message|>"))
        self.assertFalse(could_start_header("to=user\n<|message|>"))

    def test_message_marker_must_follow_recipient_directly(self):
        # Another "<" before <|message|> means the marker does not open a body.
        self.assertFalse(could_start_header("to=foo<x <|message|> y"))
        self.assertFalse(could_start_header("to=foo < <|message|>"))

    def test_complete_headers_are_accepted(self):
        self.assertTrue(could_start_header("to=user<|message|>hello"))
        self.assertTrue(could_start_header("to=echo<|message|><atem:function_calls>"))
        self.assertTrue(could_start_header(" to=self<|message|>reasoning"))
        self.assertTrue(could_start_header("to=user<|message|>"))
        # An empty recipient still reaches <|message|> directly.
        self.assertTrue(could_start_header("to=<|message|>hello"))
        self.assertTrue(could_start_header("to=<|mess"))


if __name__ == "__main__":
    import unittest

    unittest.main()
