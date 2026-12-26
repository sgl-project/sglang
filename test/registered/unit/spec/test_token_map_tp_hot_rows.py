import unittest

import torch

from sglang.srt.speculative.eagle_worker_v2 import owned_hot_rows, rank_hot_slice
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _gathered_draft_head(full_head, hot_token_id, tp_size):
    """Simulate the TP ranks: per-rank owned rows, the all-reduce sum, each rank's share,
    and the draft logits all-gather (concatenation in rank order)."""
    shards = full_head.chunk(tp_size)
    reduced = sum(owned_hot_rows(shards[r], hot_token_id, r) for r in range(tp_size))
    return torch.cat([rank_hot_slice(reduced, r, tp_size) for r in range(tp_size)])


class TestTokenMapTpHotRows(CustomTestCase):
    def test_gathered_rows_follow_hot_ids(self):
        torch.manual_seed(0)
        for tp_size in (2, 4):
            for dtype in (torch.float32, torch.bfloat16):
                full_head = torch.randn(32, 8).to(dtype)
                # Unsorted ids drawn from every shard.
                hot_token_id = torch.randperm(32)[:16]
                gathered = _gathered_draft_head(full_head, hot_token_id, tp_size)
                self.assertTrue(torch.equal(gathered, full_head[hot_token_id]))


if __name__ == "__main__":
    unittest.main()
