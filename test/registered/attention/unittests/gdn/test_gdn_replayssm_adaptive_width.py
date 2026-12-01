"""Accepted GDN updates must remain representable when the verify tier widens."""

import os
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_after_verify,
    commit_gdn_replayssm_spec,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=6, stage="base-b", runner_config="1-gpu-large")


class TestGDNReplaySSMAdaptiveWidth(unittest.TestCase):
    def test_immediate_commit_preserves_accepted_updates(self):
        # Unit keys and updates with zero log-decay add one to checkpoint[0, 0]
        # per accepted position. The live state is that value plus ring history.
        device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
        capacity, max_width = 16, 8
        rows = torch.arange(2, dtype=torch.int32, device=device)
        cursor = torch.zeros_like(rows)
        base = torch.zeros_like(rows)
        flush = torch.zeros_like(rows, dtype=torch.int8)
        records = torch.zeros(1, 2, 1, capacity, 32, dtype=torch.float16, device=device)
        records[..., 0] = 1
        state = SimpleNamespace(
            temporal=torch.zeros(1, 2, 1, 32, 32, dtype=torch.float32, device=device),
            replayssm_k=records,
            replayssm_d=records.clone(),
            replayssm_g=torch.zeros(1, 2, 1, capacity, device=device),
            replayssm_rawv=None,
            replayssm_rawk=None,
            conv=[],
            intermediate_conv_window=[],
        )
        total = torch.zeros_like(rows)
        steps = [(1, [1, 1])] * 14 + [(8, [4, 3]), (8, [1, 1])]
        history = []
        for width, accepted in steps:
            self.assertLessEqual(int(cursor.max()) + width, capacity)
            counts = torch.tensor(accepted, device=device, dtype=torch.int32)
            commit_gdn_replayssm_after_verify(
                spec_state=state,
                write_pos=cursor,
                cache_base=base,
                is_flush=flush,
                state_batch_indices=rows,
                replay_indices=rows,
                accept_lens=counts,
                last_correct_step_indices=counts - 1,
                fold_every_commit=False,
                max_spec_len=width,
                next_verify_width_bound=max_width,
            )
            total += counts
            committed = state.temporal[0, :, 0, 0, 0]
            torch.testing.assert_close(
                committed + cursor, total.float(), atol=0, rtol=0
            )
            history.append(cursor.tolist())

        # Strict boundary: eight retained records fit another width-eight window.
        self.assertEqual(history[7:9], [[8, 8], [0, 0]])
        self.assertEqual(history[-3:], [[5, 5], [0, 8], [1, 0]])

    def test_default_cursor_policy_keeps_two_current_windows(self):
        device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
        cursor = torch.tensor([11, 12], dtype=torch.int32, device=device)
        rows = torch.arange(2, dtype=torch.int32, device=device)
        flush = torch.zeros_like(cursor, dtype=torch.int8)
        commit_gdn_replayssm_spec(
            write_pos=cursor,
            cache_base=torch.zeros_like(cursor),
            is_flush=flush,
            num_accepted=torch.ones_like(cursor),
            replay_indices=rows,
            state_batch_indices=rows,
            max_cache_len=16,
            max_spec_len=2,
            null_block_id=-1,
        )
        self.assertEqual(cursor.tolist(), [12, 13])
        self.assertEqual(flush.tolist(), [0, 1])

    def test_bound_must_cover_current_width_and_fit_ring(self):
        cursor = torch.zeros(1, dtype=torch.int32)
        for width, bound in [(8, 7), (1, 17)]:
            with self.subTest(width=width, bound=bound), self.assertRaises(ValueError):
                commit_gdn_replayssm_spec(
                    cursor,
                    cursor,
                    cursor,
                    cursor,
                    cursor,
                    cursor,
                    max_cache_len=16,
                    max_spec_len=width,
                    next_verify_width_bound=bound,
                )


if __name__ == "__main__":
    unittest.main()
