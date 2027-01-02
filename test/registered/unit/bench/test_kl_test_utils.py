"""Regression tests for alignment of decode and teacher-forced logprobs."""

import unittest
from unittest.mock import patch

from sglang.test import kl_test_utils as kl
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKLAlignment(CustomTestCase):
    def test_missing_first_decode_logprob(self):
        # A retracted request can lose the first logprob. Comparing the
        # remaining suffix with the same suffix on replay would give zero KL.
        result = {
            "output_ids": [7, 8],
            "meta_info": {"output_token_logprobs": [(-0.2, 8, None)]},
        }
        with self.assertRaisesRegex(AssertionError, "output_token_logprobs"):
            kl._extract_output_logprobs(result)

    def test_output_logprob_for_wrong_token(self):
        result = {
            "output_ids": [7],
            "meta_info": {"output_token_logprobs": [(-0.2, 8, None)]},
        }
        with self.assertRaisesRegex(AssertionError, "output_token_logprobs"):
            kl._extract_output_logprobs(result)

    @patch.object(kl, "_flush_cache")
    @patch.object(kl, "_generate")
    def test_replay_scores_the_entire_input(self, generate, flush_cache):
        entries = [(None, 1, None), (-0.1, 7, None), (-0.2, 8, None)]
        generate.return_value = [{"meta_info": {"input_token_logprobs": entries}}]
        output = [[-0.1, -0.2]]
        self.assertEqual(kl._get_input_logprobs("", [[1, 7, 8]], output), output)
        entries.pop(0)
        with self.assertRaisesRegex(AssertionError, "input_token_logprobs"):
            kl._get_input_logprobs("", [[1, 7, 8]], output)

    def test_kl_rejects_broadcast_and_truncated_batches(self):
        for scores in ([[-0.1]], [[-0.1, -0.1], [-0.1]]):
            with (
                self.subTest(scores=scores),
                self.assertRaisesRegex(AssertionError, "logprob"),
            ):
                kl.compare_kl_divergence(
                    [[-0.1, -0.1]], scores, {"m": {"kl_div": 0.01}}, "m", "test"
                )


if __name__ == "__main__":
    unittest.main()
