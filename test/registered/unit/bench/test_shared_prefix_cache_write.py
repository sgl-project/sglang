"""Incomplete cache writes must not publish a shared-prefix dataset."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.benchmark.datasets import generated_shared_prefix as gsp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSharedPrefixCacheWrite(CustomTestCase):
    def test_interrupted_cache_writes_allow_retry(self):
        class Tokenizer:
            def get_vocab(self):
                return {"one": 0, "two": 1}

        def incomplete_dump(_rows, output):
            output.write(b"incomplete")
            raise OSError("simulated write failure")

        args = dict(
            num_groups=1,
            prompts_per_group=2,
            system_prompt_len=4,
            question_len=2,
            output_len=1,
            range_ratio=1,
            tokenizer=Tokenizer(),
            seed=0,
            ordered=True,
            input_ids=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            cache_dir = home / ".cache" / "sglang" / "benchmark"
            with patch.object(Path, "home", return_value=home):
                with patch.object(gsp.pickle, "dump", side_effect=incomplete_dump):
                    with self.assertRaisesRegex(OSError, "simulated write failure"):
                        gsp.sample_generated_shared_prefix_requests(**args)

                self.assertEqual(list(cache_dir.iterdir()), [])
                generated = gsp.sample_generated_shared_prefix_requests(**args)
                cached = gsp.sample_generated_shared_prefix_requests(**args)
                self.assertEqual(len(list(cache_dir.glob("*.pkl"))), 1)
                self.assertEqual(cached, generated)
                self.assertEqual(len(cached), 2)

                (cache_file,) = cache_dir.glob("*.pkl")
                complete_bytes = cache_file.read_bytes()
                for size in (0, 8):
                    with self.subTest(size=size):
                        cache_file.write_bytes(complete_bytes[:size])
                        recovered = gsp.sample_generated_shared_prefix_requests(**args)
                        self.assertEqual(len(recovered), 2)
                        self.assertEqual(
                            gsp.sample_generated_shared_prefix_requests(**args),
                            recovered,
                        )
                        self.assertEqual(list(cache_dir.iterdir()), [cache_file])


if __name__ == "__main__":
    unittest.main()
