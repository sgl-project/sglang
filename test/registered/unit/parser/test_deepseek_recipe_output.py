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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
