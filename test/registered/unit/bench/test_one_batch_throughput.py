"""CPU regression tests for standalone one-batch benchmark reporting."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestOneBatchThroughput(CustomTestCase):
    def _run(self, custom_inputs=None, batch_size=2):
        maybe_stub_sgl_kernel()
        from sglang.benchmark import one_batch

        runner = Mock(
            spec=[
                "clear",
                "cleanup",
                "decode",
                "extend",
                "max_batch_size",
                "synchronize",
            ]
        )
        runner.max_batch_size.return_value = 2
        runner.extend.return_value = (None, None, None)
        runner.decode.return_value = (None, None)
        reqs = one_batch.prepare_synthetic_inputs_for_latency_test(
            batch_size=batch_size,
            input_len=1024,
            custom_inputs=custom_inputs,
            output_len=2,
        )
        clock = SimpleNamespace(perf_counter=iter([0.0, 2.0, 2.0, 4.0]).__next__)
        with patch.object(one_batch, "time", clock):
            return one_batch.latency_test_run_once(
                run_name="test",
                model_runner=runner,
                rank_print=lambda _: None,
                reqs=reqs,
                batch_size=batch_size,
                input_len=1024,
                output_len=2,
                log_decode_step=0,
                profile=False,
                profile_record_shapes=False,
                profile_activities=(),
                profile_prefix="",
                profile_stage="all",
                tp_rank=0,
            )

    def test_custom_prompts_report_actual_tokens(self):
        """Report custom prompt lengths and throughput independently of --input-len."""
        for lengths, expected in [
            ((50, 50), (50, 50.0, 26.0)),
            ((50, 1051), (550.5, 550.5, 276.25)),
        ]:
            with self.subTest(lengths=lengths):
                result = self._run([list(range(n)) for n in lengths])
                self.assertEqual(
                    (
                        result["input_len"],
                        result["prefill_throughput"],
                        result["overall_throughput"],
                    ),
                    expected,
                )

    def test_synthetic_results_keep_jsonl_values(self):
        """Synthetic results retain the same fields and integer input_len."""
        self.assertEqual(
            json.dumps(self._run()) + "\n",
            '{"run_name": "test", "batch_size": 2, "input_len": 1024, "output_len": 2, '
            '"prefill_latency": 2.0, "prefill_throughput": 1024.0, '
            '"median_decode_latency": 2.0, "median_decode_throughput": 1.0, '
            '"total_latency": 4.0, "overall_throughput": 513.0}\n',
        )

    def test_empty_batch_keeps_input_len(self):
        """A batch size of 0 in a sweep still reports, instead of dividing by zero."""
        result = self._run(batch_size=0)
        self.assertEqual(
            (result["input_len"], result["prefill_throughput"]), (1024, 0.0)
        )


if __name__ == "__main__":
    unittest.main()
