"""CPU regressions for dataset filtering in the standalone HiCache benchmark."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_HICACHE_DIR = Path(__file__).resolve().parents[4] / "benchmark" / "hicache"


class _Tokenizer:
    def encode(self, text):
        return text.split()


class TestHiCacheDatasetFiltering(CustomTestCase):
    def test_no_eligible_conversations_raises_instead_of_hanging(self):
        """A positive request count must not retry an unusable dataset forever."""
        filtered = {
            "conversations": [
                {"from": "human", "value": "one two three four"},
                {"from": "gpt", "value": "short"},
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name, rows in (("empty", []), ("filtered", [filtered])):
                (root / f"{name}.json").write_text(json.dumps(rows))

            # On regression, stop the stuck sampler without hanging the test runner.
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """\
import sys
from data_processing import sample_sharegpt_requests

class Tokenizer:
    def encode(self, text):
        return text.split()

for filename in sys.argv[1:]:
    try:
        sample_sharegpt_requests(filename, 1, Tokenizer())
    except ValueError as error:
        if "No conversations match" not in str(error):
            raise
    else:
        raise AssertionError(f"Expected no eligible conversations in {filename}")
""",
                    str(root / "empty.json"),
                    str(root / "filtered.json"),
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([str(_HICACHE_DIR), *sys.path]),
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_eligible_conversations_are_reused_to_reach_request_count(self):
        with patch.object(sys, "path", [str(_HICACHE_DIR), *sys.path]):
            data_processing = import_module("data_processing")
        rows = [[("too short", "short")], [("two words", "another two")]]

        result = data_processing.common_filter_chat(
            3, rows, _Tokenizer(), 2, 2, None, None, None
        )
        self.assertEqual(result, [[("two words", 2, 2)]] * 3)


if __name__ == "__main__":
    unittest.main()
