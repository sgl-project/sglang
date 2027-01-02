"""Check the host snapshot of an attention-DP exchange."""

import unittest
from dataclasses import FrozenInstanceError, replace

import torch

from sglang.srt.model_executor.mlp_sync_metadata import MLPSyncBatchMetadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class TestMLPSyncBatchMetadata(unittest.TestCase):
    def test_cohort_preserves_extension_and_departure_columns(self):
        from sglang.srt.managers.scheduler_components.dp_attn import MLPSyncBatchInfo

        info = MLPSyncBatchInfo(
            num_dp_ranks=2,
            tp_size=1,
            cp_size=1,
            num_tokens=8,
            num_tokens_for_logprob=8,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            is_extend_in_batch=False,
            local_can_run_tbo=True,
            local_forward_mode=3,
            profiler_decode_hold=True,
            extension_word=99,
        )
        ordinary = info._get_local_tensor("cpu")
        fallback = info._get_fallback_tensor("cpu")
        info.local_cohort = (8, 2, 4096)
        local = info._get_local_tensor("cpu")
        idle = info._get_fallback_tensor("cpu")
        for old, new in ((ordinary, local), (fallback, idle)):
            torch.testing.assert_close(new[:-4], old[:-1])
            self.assertEqual(new[-1].item(), old[-1].item())
        self.assertEqual(local[16].item(), 99)
        snapshot = MLPSyncBatchMetadata.from_exchange(torch.stack([local, idle]))
        self.assertEqual(snapshot.num_requests, (8, 0))
        self.assertEqual(snapshot.num_decode_requests, (2, 0))
        self.assertEqual(snapshot.max_prefix_tokens, (4096, 0))

    def test_mixed_cohort_is_an_independent_immutable_snapshot(self):
        rows = torch.zeros((3, 21), dtype=torch.int64)
        rows[:, 0] = torch.tensor([128, 4, 0])
        rows[:, 5] = torch.tensor([3, 2, 4])
        rows[:, 13] = 42  # DP step id
        rows[:, 14] = 1  # full GC vote
        rows[:, 15] = 1  # profiler decode hold
        rows[:, 16] = 9  # scheduler extension word
        rows[:, 17:20] = torch.tensor([[8, 2, 4096], [4, 4, 8193], [0, 0, 0]])
        rows[:, 20] = torch.tensor([1, 0, 0])  # elastic EP departure votes
        snapshot = MLPSyncBatchMetadata.from_exchange(rows)
        rows.zero_()

        self.assertEqual(snapshot.forward_modes, (3, 2, 4))
        self.assertEqual(snapshot.num_tokens, (128, 4, 0))
        self.assertEqual(snapshot.num_requests, (8, 4, 0))
        self.assertEqual(snapshot.num_decode_requests, (2, 4, 0))
        self.assertEqual(snapshot.max_prefix_tokens, (4096, 8193, 0))
        self.assertEqual(replace(snapshot), snapshot)
        with self.assertRaises(FrozenInstanceError):
            snapshot.num_requests = ()


if __name__ == "__main__":
    unittest.main()
