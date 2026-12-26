"""Unit tests for chunk-based streaming ASR rollback state."""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import unittest

from sglang.srt.entrypoints.openai.streaming_asr import StreamingASRState
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def make_state(unfixed_token_num=2):
    return StreamingASRState(
        chunk_size_sec=2.0,
        unfixed_chunk_num=2,
        unfixed_token_num=unfixed_token_num,
    )


class TestStreamingASRState(CustomTestCase):
    def test_unspaced_cjk_uses_character_rollback(self):
        state = make_state()

        updates = [
            ("今天我们", "今天", "今天"),
            ("今天我们一起来", "我们一", "今天我们一"),
            ("今天我们一起来学习", "起来", "今天我们一起来"),
        ]
        for transcript, expected_delta, expected_confirmed in updates:
            with self.subTest(transcript=transcript):
                self.assertEqual(state.update(transcript), expected_delta)
                self.assertEqual(state.confirmed_text, expected_confirmed)

        self.assertEqual(state.emitted_text, "今天我们一起来")

    def test_unspaced_cjk_finalize_releases_only_unfixed_tail(self):
        state = make_state()
        for transcript in ["今天我们", "今天我们一起来", "今天我们一起来学习"]:
            state.update(transcript)

        self.assertEqual(state.finalize(), "学习")
        self.assertEqual(state.confirmed_text, "今天我们一起来学习")
        self.assertEqual(state.emitted_text, "今天我们一起来学习")
        self.assertEqual(state.finalize(), "")

    def test_unspaced_cjk_short_transcript_finalizes_once(self):
        state = make_state(unfixed_token_num=5)

        self.assertEqual(state.update("你好"), "")
        self.assertEqual(state.finalize(), "你好")
        self.assertEqual(state.emitted_text, "你好")
        self.assertEqual(state.finalize(), "")

    def test_spaced_cjk_keeps_word_rollback(self):
        state = make_state()

        self.assertEqual(state.update("你好 世界"), "")
        self.assertEqual(state.update("你好 世界 大家"), "你好")
        self.assertEqual(state.finalize(), "世界 大家")
        self.assertEqual(state.emitted_text, "你好 世界 大家")
        self.assertEqual(state.finalize(), "")

    def test_unspaced_cjk_keeps_non_cjk_words_intact(self):
        state = make_state()

        self.assertEqual(state.update("请使用Python"), "请使")
        self.assertEqual(state.confirmed_text, "请使")
        self.assertEqual(state.update("请使用Python3.12。"), "用")
        self.assertEqual(state.confirmed_text, "请使用")
        self.assertEqual(state.finalize(), "Python3.12。")
        self.assertEqual(state.emitted_text, "请使用Python3.12。")

    def test_spaced_english_keeps_word_rollback(self):
        state = make_state()

        self.assertEqual(state.update("hello world again"), "hello")
        self.assertEqual(state.confirmed_text, "hello")
        self.assertEqual(state.update("hello world again today"), "world")
        self.assertEqual(state.confirmed_text, "hello world")
        self.assertEqual(state.finalize(), "again today")
        self.assertEqual(state.emitted_text, "hello world again today")


if __name__ == "__main__":
    unittest.main()
