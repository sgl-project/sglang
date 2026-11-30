"""Regression tests for vLLM stream usage in the one-batch benchmark."""

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.benchmark import one_batch_server
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestOneBatchVllmUsage(CustomTestCase):
    def run_batch(self, events):
        lines = [f"data: {json.dumps(event)}".encode() for event in events]
        lines.append(b"data: [DONE]")
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            iter_lines=lambda **kwargs: iter(lines),
        )
        with (
            patch.object(one_batch_server, "_flush_cache_with_retry"),
            patch.object(
                one_batch_server, "_get_cache_tokens_once_counted", return_value=None
            ),
            patch.object(
                one_batch_server.requests,
                "post",
                return_value=contextlib.nullcontext(response),
            ) as post,
        ):
            result = one_batch_server.run_one_case(
                url="http://127.0.0.1:1",
                batch_size=2,
                input_len=2,
                output_len=8,
                temperature=0,
                ignore_eos=False,
                return_logprob=False,
                stream_interval=1,
                input_len_step_percentage=0,
                run_name="usage regression",
                result_filename="",
                tokenizer=SimpleNamespace(encode=lambda _: [4, 5]),
                fixed_prompt_file=str(self.prompt),
                backend="vllm",
                model_name="test-model",
            )
        return result, post.call_args.kwargs["json"]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.prompt = Path(directory.name) / "prompt.txt"
        self.prompt.write_text("short input", encoding="utf-8")

    def test_uses_returned_token_count_when_available(self):
        for reported_count, expected in ((3, 3), (0, 0), (None, 16)):
            with self.subTest(reported_count=reported_count):
                events = [{"choices": [{"index": 0}, {"index": 1}]}]
                if reported_count is not None:
                    events.append(
                        {"choices": [], "usage": {"completion_tokens": reported_count}}
                    )
                result, payload = self.run_batch(events)
                self.assertEqual(result.total_output_tokens, expected)
                self.assertEqual(payload["stream_options"], {"include_usage": True})

    def test_reports_missing_indices_instead_of_computing_throughput(self):
        for indices in ([0], [0, 0], [0, 8]):
            with self.subTest(indices=indices):
                events = [
                    {"choices": [{"index": i} for i in indices]},
                    {"choices": [], "usage": {"completion_tokens": 1}},
                ]
                with self.assertRaisesRegex(
                    RuntimeError, r"No stream chunk received for request indices \[1\]"
                ):
                    self.run_batch(events)


if __name__ == "__main__":
    unittest.main()
