import sys
import unittest

import pytest

from sglang.srt.parser.deepseek_recipe_output import (
    DeepSeekRecipeOutputParser,
    whole_tool_calls,
)
from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def _tokenizer_file():
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


class TestDeepSeekRecipeOutputCompleteness(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from tokenizers import Tokenizer

        cls.tokenizer = Tokenizer.from_file(_tokenizer_file())
        cls.deepseek_recipe = DeepSeekRecipe("dsv41", cls.tokenizer)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _parser(self, *, stop=()):
        return DeepSeekRecipeOutputParser(
            self.deepseek_recipe,
            thinking_stage=None,
            parse_tool_calls=True,
            stop=stop,
        )

    def test_stop_string_mid_tool_call_marks_incomplete_and_forbids_tool_calls_finish(
        self,
    ):
        """A DSML tool call truncated by a stop string leaves invalid JSON
        arguments and must be reported in incomplete_tool_call_indices."""
        truncated = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="write_note">\n'
            '<｜DSML｜ parameter name="text" string="true">alpha ZZSTOPZZ'
        )
        token_ids = self._encode(truncated)

        # Non-streaming finish in one step.
        parser = self._parser(stop=["ZZSTOPZZ"])
        delta = parser.finish(token_ids, {"type": "stop", "matched": "ZZSTOPZZ"})
        calls = whole_tool_calls(delta)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "write_note")
        self.assertEqual(parser.incomplete_tool_call_indices, {0})

        # Streaming token-by-token produces the same incomplete index set.
        stream_parser = self._parser(stop=["ZZSTOPZZ"])
        for token_id in token_ids[:-1]:
            stream_parser.feed([token_id])
        stream_parser.finish(token_ids[-1:], {"type": "stop", "matched": "ZZSTOPZZ"})
        self.assertEqual(stream_parser.incomplete_tool_call_indices, {0})

    def test_complete_and_partial_calls_track_exact_incomplete_indices(self):
        """Complete calls (including zero-arg calls) reconcile to empty; a
        truncated second call marks only index 1."""
        complete = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="ping">\n</｜DSML｜ invoke>\n'
            '<｜DSML｜ invoke name="write_note">\n'
            '<｜DSML｜ parameter name="text" string="true">ok</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        parser = self._parser()
        parser.finish(self._encode(complete), {"type": "stop", "matched": None})
        self.assertEqual(parser.incomplete_tool_call_indices, set())

        mixed = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="ping">\n</｜DSML｜ invoke>\n'
            '<｜DSML｜ invoke name="write_note">\n'
            '<｜DSML｜ parameter name="text" string="true">partial ZZSTOPZZ'
        )
        mixed_parser = self._parser(stop=["ZZSTOPZZ"])
        mixed_parser.finish(
            self._encode(mixed), {"type": "stop", "matched": "ZZSTOPZZ"}
        )
        self.assertEqual(mixed_parser.incomplete_tool_call_indices, {1})

    def test_text_only_stream_does_not_poll_finished_twice_per_chunk(self):
        """Text-only streaming chunks must not perform a post-push `.finished`
        poll (at most one `.finished` check per `feed()` call)."""
        parser = self._parser()
        raw_processor = parser._processor

        class CountingProcessor:
            def __init__(self, inner):
                self._inner = inner
                self.finished_reads = 0

            @property
            def finished(self):
                self.finished_reads += 1
                return self._inner.finished

            def push(self, chunk):
                return self._inner.push(chunk)

            def finish(self):
                return self._inner.finish()

        spy = CountingProcessor(raw_processor)
        parser._processor = spy

        token_ids = self._encode("Hello from a plain text stream with no tool calls.")
        for token_id in token_ids:
            reads_before = spy.finished_reads
            parser.feed([token_id])
            self.assertEqual(spy.finished_reads - reads_before, 1)

        parser.finish([], {"type": "stop", "matched": None})
        self.assertEqual(parser.incomplete_tool_call_indices, set())

    def test_two_valid_calls_settle_before_second_call_opens_and_drop_buffers(self):
        """Each valid DeepSeek call settles as soon as its JSON object closes
        (before a second call opens and before `finish()`), dropping buffered
        fragments immediately."""
        first_call = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Tokyo</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
        )
        second_call = (
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        parser = self._parser()
        parser.feed(self._encode(first_call))
        self.assertEqual(parser.incomplete_tool_call_indices, set())
        self.assertIsNotNone(parser._open_call)
        self.assertIsNone(parser._open_call.fragments)

        parser.feed(self._encode(second_call))
        self.assertEqual(parser.incomplete_tool_call_indices, set())
        self.assertIsNotNone(parser._open_call)
        self.assertIsNone(parser._open_call.fragments)

        parser.finish([], {"type": "stop", "matched": None})
        self.assertEqual(parser.incomplete_tool_call_indices, set())
        self.assertIsNone(parser._open_call)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
