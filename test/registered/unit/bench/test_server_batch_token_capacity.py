"""Unit tests for the server_batch token-capacity skip guard across DP ranks."""

import unittest

from sglang.benchmark.server_batch import should_skip_due_to_token_capacity
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Two DP ranks, each with 1,500 tokens of KV capacity (3,000 in aggregate).
THRESHOLD = 3000
INPUT_LEN = 900
OUTPUT_LEN = 100  # 1,000 tokens per request


def _skip(batch_size, num_dp_ranks, input_len_list="", threshold=THRESHOLD):
    return should_skip_due_to_token_capacity(
        batch_size,
        INPUT_LEN,
        OUTPUT_LEN,
        threshold,
        input_len_list,
        num_dp_ranks,
    )


class TestTokenCapacityDpRanks(CustomTestCase):
    def test_uniform_uneven_batch_skips_like_input_len_list(self):
        # batch 3 over 2 ranks: the heaviest rank holds ceil(3/2)=2 requests
        # (2,000 tokens > 1,500), although the aggregate is exactly 3,000.
        for batch_size, num_dp_ranks in ((3, 2), (5, 2), (4, 3), (7, 4)):
            with self.subTest(batch_size=batch_size, num_dp_ranks=num_dp_ranks):
                self.assertTrue(_skip(batch_size, num_dp_ranks, str(INPUT_LEN)))
                self.assertTrue(_skip(batch_size, num_dp_ranks))

    def test_uniform_matches_equivalent_input_len_list(self):
        for num_dp_ranks in (1, 2, 3, 4):
            for batch_size in range(1, 13):
                for threshold in (999, 1000, 2000, 2999, 3000, 4000, 6000, 12000):
                    with self.subTest(
                        batch_size=batch_size,
                        num_dp_ranks=num_dp_ranks,
                        threshold=threshold,
                    ):
                        self.assertEqual(
                            _skip(batch_size, num_dp_ranks, threshold=threshold),
                            _skip(
                                batch_size,
                                num_dp_ranks,
                                str(INPUT_LEN),
                                threshold=threshold,
                            ),
                        )

    def test_exact_fit_still_runs(self):
        # batch 2 over 2 ranks: one 1,000-token request per rank fits.
        self.assertFalse(_skip(2, 2))
        self.assertFalse(_skip(2, 2, str(INPUT_LEN)))
        # batch 4 over 2 ranks: two requests per rank, 2,000 > 1,500.
        self.assertTrue(_skip(4, 2))
        # Exactly at the per-rank capacity is not skipped (strict >).
        self.assertFalse(_skip(4, 2, threshold=4000))
        self.assertFalse(_skip(3, 2, threshold=4000))

    def test_single_rank_uses_aggregate(self):
        self.assertFalse(_skip(3, 1))
        self.assertFalse(_skip(3, 1, str(INPUT_LEN)))
        self.assertTrue(_skip(4, 1))
        self.assertTrue(_skip(4, 1, str(INPUT_LEN)))

    def test_capacity_check_bypass_still_applies(self):
        # --skip-token-capacity-check sets the threshold to infinity.
        self.assertFalse(_skip(3, 2, threshold=float("inf")))
        self.assertFalse(_skip(3, 2, str(INPUT_LEN), threshold=float("inf")))

    def test_ragged_input_len_list_unchanged(self):
        # Round-robin: rank 0 gets requests 0 and 2.
        f = should_skip_due_to_token_capacity
        # lens 1400, 100, 1400 -> rank0 2*(..+100): 1500+200+1500=3200 -> 6400
        self.assertTrue(f(3, 900, 100, 3000, "1400,100,1400", 2))
        # lens 400, 400, 400 -> heaviest rank 2 requests = 1000 -> 2000
        self.assertFalse(f(3, 900, 100, 3000, "400", 2))
        # lens 1000, 100, 900: rank0 = 1100 + 1000 = 2100 -> 4200
        self.assertTrue(f(3, 900, 100, 3000, "1000,100,900", 2))
        # lens 200, 1500, 200: rank0 = 300+300 = 600, rank1 = 1600 -> 3200
        self.assertTrue(f(3, 900, 100, 3000, "200,1500,200", 2))


if __name__ == "__main__":
    unittest.main()
