import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.dspark_components.dspark_planner import (
    dp_global_verify_tier_num_tokens,
    local_verify_tier_num_tokens,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class TestDpGlobalVerifyTierNumTokens(CustomTestCase):
    def test_any_sentinel_pins_everyone(self):
        # The sweep never emits a -1 contribution, so this is the only guard
        # on "any rank without a budget pins everyone"; losing it forks graph
        # keys across DP ranks.
        self.assertIsNone(
            dp_global_verify_tier_num_tokens(global_tier_num_tokens=[100, -1, 50, 0])
        )


class TestDraftDpSyncMetadata(CustomTestCase):
    def test_preserves_unscaled_request_counts_for_cuda_graph_admission(self):
        proposer = DraftBlockProposer.__new__(DraftBlockProposer)
        proposer._dp_moe_sync = True
        proposer._draft_block_spec_info = SimpleNamespace(
            num_tokens_per_req=6,
            num_tokens_for_logprob_per_req=1,
        )
        proposer.draft_model_runner = SimpleNamespace(device="cpu")
        proposer._num_token_non_padded = torch.empty((1,), dtype=torch.int32)
        proposer._num_token_non_padded_value = None
        proposer._dp_meta_host = None
        proposer._dp_meta_device = None
        proposer._dp_meta_copied = []
        proposer._dp_meta_slot = 0

        forward_batch = SimpleNamespace(input_ids=torch.arange(6))
        batch = SimpleNamespace(
            global_num_tokens=[1, 3, 0, 2],
            global_num_tokens_for_logprob=[1, 3, 0, 2],
            can_run_decode_cuda_graph=True,
            is_extend_in_batch=False,
            dp_spec_prefill_coordination_applied=False,
        )

        with patch(
            "sglang.srt.speculative.dspark_components.dspark_draft.enable_num_token_non_padded",
            return_value=True,
        ):
            proposer._fill_dp_moe_sync_metadata(forward_batch, batch)

        self.assertEqual(
            forward_batch.original_global_num_tokens_cpu,
            [1, 3, 0, 2],
        )
        self.assertEqual(forward_batch.global_num_tokens_cpu, [6, 18, 0, 12])
        self.assertEqual(forward_batch.global_num_tokens_gpu.tolist(), [6, 18, 0, 12])
        self.assertEqual(
            forward_batch.global_num_tokens_for_logprob_gpu.tolist(), [1, 3, 0, 2]
        )
        # The LOCAL count reuses the proposer's persistent buffer; the GLOBAL
        # count is the invariant every DP rank agrees on.
        self.assertIs(
            forward_batch.num_token_non_padded, proposer._num_token_non_padded
        )
        self.assertEqual(forward_batch.num_token_non_padded.item(), 6)
        self.assertEqual(forward_batch.num_token_non_padded_cpu, 6)
        self.assertEqual(forward_batch.global_num_token_non_padded.item(), 6)
        self.assertEqual(forward_batch.global_num_token_non_padded.dtype, torch.int32)
        self.assertEqual(forward_batch.global_num_token_non_padded_cpu, 6)
        self.assertTrue(forward_batch.can_run_decode_cuda_graph)

    def test_dp_meta_slots_alternate_without_mixing_rows(self):
        """Each fill must publish its own counts and logprob counts, and a slot
        may only be rewritten after the fill that used it two steps earlier."""
        proposer = DraftBlockProposer.__new__(DraftBlockProposer)
        proposer._dp_meta_host = None
        proposer._dp_meta_device = None
        proposer._dp_meta_copied = []
        proposer._dp_meta_slot = 0
        steps = [
            ([6, 18, 0, 12], [1, 3, 0, 2]),
            ([12, 6, 6, 0], [2, 1, 1, 0]),
            ([0, 0, 24, 6], [0, 0, 4, 1]),
        ]
        staged = []
        for gnt, gnt_logprob in steps:
            counts, logprob = proposer._stage_dp_meta(gnt, gnt_logprob, "cpu")
            self.assertEqual(counts.tolist(), gnt)
            self.assertEqual(logprob.tolist(), gnt_logprob)
            staged.append((counts, logprob))
        self.assertNotEqual(staged[0][0].data_ptr(), staged[1][0].data_ptr())
        self.assertEqual(staged[0][0].data_ptr(), staged[2][0].data_ptr())
        self.assertEqual(staged[0][1].data_ptr(), staged[2][1].data_ptr())
        self.assertEqual(staged[1][0].tolist(), steps[1][0])


class TestBusyIdleGraphKeyIdentity(CustomTestCase):
    def test_busy_and_idle_floors_agree_on_random_topologies(self):
        rng = random.Random(20260703)
        for _ in range(2000):
            verify_num_draft_tokens = rng.randint(2, 8)
            min_verify_len = rng.randint(0, verify_num_draft_tokens - 1)
            effective_min = max(min_verify_len, 1)
            num_ranks = rng.randint(1, 8)
            contributions = []
            num_reqs_per_rank = []
            for _ in range(num_ranks):
                if rng.random() < 0.3:
                    num_reqs_per_rank.append(0)
                    contributions.append(0)
                    continue
                bs = rng.randint(1, 512)
                budget = rng.randint(0, bs * verify_num_draft_tokens)
                num_reqs_per_rank.append(bs)
                contributions.append(
                    local_verify_tier_num_tokens(
                        bs=bs,
                        verify_token_budget=budget,
                        verify_num_draft_tokens=verify_num_draft_tokens,
                        min_verify_len=min_verify_len,
                    )
                )
            tier_num_tokens = dp_global_verify_tier_num_tokens(
                global_tier_num_tokens=contributions
            )
            global_num_reqs = max(num_reqs_per_rank)
            if tier_num_tokens is None:
                self.assertEqual(global_num_reqs, 0)
                continue

            self.assertGreaterEqual(tier_num_tokens, global_num_reqs * effective_min)
            self.assertLessEqual(
                tier_num_tokens, global_num_reqs * verify_num_draft_tokens
            )

            busy_floor = min(tier_num_tokens, global_num_reqs * verify_num_draft_tokens)
            self.assertEqual(busy_floor, tier_num_tokens)

            idle_lens_total = global_num_reqs
            idle_bucket_input = max(idle_lens_total, tier_num_tokens)
            self.assertEqual(idle_bucket_input, tier_num_tokens)


if __name__ == "__main__":
    unittest.main()
