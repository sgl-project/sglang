"""Static batch input shapes and token accounting without loading model weights."""

import argparse
import unittest
from unittest.mock import Mock, patch

from sglang.benchmark import model_batch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestModelBatch(CustomTestCase):
    def test_skewed_batch(self):
        parser = argparse.ArgumentParser()
        model_batch.ModelBatchArgs.add_cli_args(parser)
        args = model_batch.ModelBatchArgs.from_cli_args(
            parser.parse_args(
                "--batch-size 4 --skewed-input-lens 128 512 1024 2048".split()
            )
        )
        reqs = model_batch.prepare_synthetic_inputs_for_latency_test(
            4, args.input_len[0], skewed_input_lens=args.skewed_input_lens
        )
        self.assertEqual([r.extend_end for r in reqs], [128, 512, 1024, 2048])
        self.assertEqual(
            [len(r.origin_input_ids) for r in reqs], [128, 512, 1024, 2048]
        )

    def test_invalid_shapes(self):
        for kwargs in (
            {"batch_size": (2, 4)},
            {"batch_size": (1,)},
            {"input_len": (128, 256)},
            {"prompt_filename": "prompts.txt"},
            {"correctness_test": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                model_batch.ModelBatchArgs(
                    **{"batch_size": (2,), "skewed_input_lens": (1, 4), **kwargs}
                )
        with self.assertRaises(ValueError):
            model_batch.ModelBatchArgs(skewed_input_lens=(0,))

    def test_custom_prompt_token_budget(self):
        """Configured length used to inflate throughput and skip batches that fit."""
        args = model_batch.ModelBatchArgs(
            batch_size=(2,), prompt_filename="prompts.txt"
        )
        reqs = model_batch.prepare_synthetic_inputs_for_latency_test(
            2, 1024, custom_inputs=[[1], [2, 3, 4, 5]], output_len=2
        )
        runner = Mock()
        runner.max_batch_size = lambda il, ol: budget // (il + ol)
        runner.extend.return_value = (None, None, None)
        runner.decode.return_value = (None, None)

        def measure():
            with patch.object(
                model_batch.time, "perf_counter", side_effect=[0, 2, 2, 3]
            ):
                return model_batch.latency_test_run_once(
                    args, runner, print, reqs, 2, 1024, 2, profile=False
                )

        budget = 4096
        result = measure()
        self.assertEqual(result["prefill_throughput"], 2.5)
        self.assertEqual(result["overall_throughput"], 3)
        self.assertEqual(result["median_decode_throughput"], 2)
        self.assertEqual(result["input_lens"], [1, 4])
        self.assertEqual(result["total_input_tokens"], 5)
        budget = 9
        self.assertIsNotNone(measure())
        budget = 8
        self.assertIsNone(measure())


if __name__ == "__main__":
    unittest.main()
