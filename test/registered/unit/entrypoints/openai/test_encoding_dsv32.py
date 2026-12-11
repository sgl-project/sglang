import unittest

from sglang.srt.entrypoints.openai import encoding_dsv32
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEncodingDSV32(unittest.TestCase):
    def test_drop_thinking_preserves_pre_user_developer_messages(self):
        """Developer messages preceding the last user turn must not be dropped by
        drop_thinking_messages(), which previously shrank full_messages and raised
        DS32EncodingError in encode_messages()."""
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "developer", "content": "Always respond in JSON."},
            {"role": "assistant", "reasoning_content": "old thought", "content": "{}"},
            {"role": "user", "content": "Hello"},
        ]

        stripped = encoding_dsv32.drop_thinking_messages(messages)
        self.assertEqual(len(stripped), len(messages))
        self.assertEqual(stripped[1], messages[1])
        self.assertNotIn("reasoning_content", stripped[2])
        self.assertEqual(stripped[2]["content"], "{}")

        prompt = encoding_dsv32.encode_messages(
            messages, thinking_mode="thinking", drop_thinking=True
        )
        self.assertIn("Always respond in JSON.", prompt)
        self.assertNotIn("old thought", prompt)
        self.assertTrue(prompt.endswith("<｜User｜>Hello<｜Assistant｜><think>"))


if __name__ == "__main__":
    unittest.main()
