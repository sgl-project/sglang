from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

import unittest

import torch

from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
    accept_sampling_sharded,
)
from sglang.test.test_utils import CustomTestCase

BS, SLOTS, WIDTH, TP = 3, 6, 64, 4
VOCAB = TP * WIDTH


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestShardedAcceptOnTargetShard(CustomTestCase):
    def test_target_shard_columns_equal_full_rows(self):
        """The sharded chain rule reads the same target columns from this rank's
        vocab shard (target_sharded) as from full rows at column vocab_start."""
        torch.manual_seed(0)
        device = "cuda"
        start = 2 * WIDTH
        full = torch.randn(BS * SLOTS, VOCAB, device=device)
        common = dict(
            candidates=torch.randint(start, start + WIDTH, (BS, SLOTS), device=device),
            draft_logits=torch.randn(BS, SLOTS - 1, WIDTH, device=device),
            temperatures=torch.full((BS,), 0.7, device=device),
            vocab_start=start,
            width=WIDTH,
            gather_stacked=lambda t: t,
            key=7,
            offset=torch.zeros(1, dtype=torch.int64, device=device),
        )
        want = accept_sampling_sharded(target_logits=full, **common)
        got = accept_sampling_sharded(
            target_logits=full[:, start : start + WIDTH].contiguous(),
            target_sharded=True,
            **common,
        )
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(g, w))


if __name__ == "__main__":
    unittest.main()
