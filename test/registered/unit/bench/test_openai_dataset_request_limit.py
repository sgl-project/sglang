"""OpenAI JSONL request limits apply to replayable records."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.benchmark.datasets.openai_dataset import sample_openai_requests
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOpenAIDatasetRequestLimit(CustomTestCase):
    def test_empty_records_do_not_use_request_slots(self):
        invalid_records = ({"tag": "metadata"}, {"messages": []})
        self.check_request_limit(invalid_records)

    def test_non_objects_do_not_use_request_slots(self):
        self.check_request_limit((None, []))

    def check_request_limit(self, invalid_records):
        valid = [
            {"messages": [{"role": "user", "content": f"q{i}"}], "temperature": 0}
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "requests.jsonl"
            records = [*invalid_records, *valid]
            trace.write_text(
                "invalid-json\n" + "\n".join(map(json.dumps, records)),
                encoding="utf-8",
            )
            tokenizer = SimpleNamespace(
                apply_chat_template=lambda *_args, **_kwargs: [1, 2]
            )
            rows = sample_openai_requests(str(trace), 2, tokenizer)
            self.assertEqual(
                [row.prompt for row in rows], [r["messages"] for r in valid[:2]]
            )
            self.assertEqual(
                [row.extra_request_body for row in rows], [{"temperature": 0}] * 2
            )
            all_rows = sample_openai_requests(str(trace), 0, tokenizer)
            self.assertEqual(
                [row.prompt for row in all_rows], [r["messages"] for r in valid]
            )


if __name__ == "__main__":
    unittest.main()
