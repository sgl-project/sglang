import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


class _Rank2Strategy(InterleaveCPStrategy):
    @property
    def cp_rank(self) -> int:
        return 2


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestInterleaveMoeCountAsync(CustomTestCase):
    def test_row_count_does_not_wait_for_queued_gpu_work(self):
        """Building the per-rank MoE row count must not block the host until the stream
        drains: it runs at the first MoE layer of every CP extend, and a blocking copy
        empties the overlap scheduler's lead."""
        strategy = _Rank2Strategy.__new__(_Rank2Strategy)
        device = torch.device("cuda")
        batch = SimpleNamespace(
            attn_cp_metadata=InterleaveContextParallelMetadata(
                per_rank_actual_token=[5, 5, 4, 4]
            ),
            input_ids=torch.zeros(3, device=device),
        )
        torch.cuda.synchronize()
        torch.cuda._sleep(2_000_000_000)
        count = strategy.moe_num_token_non_padded(batch)
        self.assertFalse(torch.cuda.current_stream().query())
        torch.cuda.synchronize()
        self.assertEqual(count.dim(), 0)
        self.assertEqual(count.dtype, torch.int32)
        self.assertEqual(count.item(), 4)
        self.assertIs(strategy.moe_num_token_non_padded(batch), count)


if __name__ == "__main__":
    unittest.main()
