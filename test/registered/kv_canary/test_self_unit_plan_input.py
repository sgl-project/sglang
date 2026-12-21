from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_forward_batch,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="extra-a-test-1-gpu-small-amd")
register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


def _make_static_plan_input(*, bs_capacity: int, device) -> PlanInput:
    return PlanInput(
        req_pool_indices=torch.zeros(bs_capacity, dtype=torch.int64, device=device),
        prefix_lens=torch.zeros(bs_capacity, dtype=torch.int64, device=device),
        extend_seq_lens=torch.zeros(bs_capacity, dtype=torch.int64, device=device),
        history_offsets=torch.zeros(bs_capacity + 1, dtype=torch.int64, device=device),
    )


class TestSelfUnitPlanInput(CustomTestCase):
    def setUp(self):
        self.device = DEFAULT_DEVICE

    def test_padded_idle_has_no_writes(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        plan = PlanInput.allocate(bs_capacity=2, device=self.device)
        plan.extend_seq_lens.fill_(1)
        plan.prefix_lens.fill_(7)
        plan.fill_from_forward_batch(
            forward_batch=SimpleNamespace(
                forward_mode=ForwardMode.IDLE,
                spec_info=None,
                req_pool_indices=torch.zeros(1, device=self.device, dtype=torch.int64),
                positions=torch.ones(8, device=self.device, dtype=torch.int64),
            )
        )
        self.assertEqual(plan.prefix_lens.tolist(), [0, 0])
        self.assertEqual(plan.extend_seq_lens.tolist(), [0, 0])

    def test_plan_input_fill_from_forward_batch_extend(self):
        """Verify extend batches populate per-forward plan inputs."""
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [1, 2], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([10, 12], dtype=torch.int32, device=self.device),
            extend_prefix_lens=torch.tensor(
                [3, 5], dtype=torch.int32, device=self.device
            ),
            extend_seq_lens=torch.tensor([7, 7], dtype=torch.int32, device=self.device),
            is_extend=True,
        )
        plan = _make_static_plan_input(bs_capacity=4, device=self.device)
        plan.fill_from_forward_batch(forward_batch=fb)
        self.assertEqual(plan.req_pool_indices[:2].tolist(), [1, 2])
        self.assertEqual(plan.req_pool_indices[2:].tolist(), [0, 0])
        self.assertEqual(plan.prefix_lens[:2].tolist(), [3, 5])
        self.assertEqual(plan.extend_seq_lens[:2].tolist(), [7, 7])
        self.assertEqual(plan.prefix_lens.dtype, torch.int64)
        self.assertEqual(plan.extend_seq_lens.dtype, torch.int64)

    def test_plan_input_fill_from_forward_batch_target_verify(self):
        """Verify target-verify batches derive draft verification spans."""
        # TARGET_VERIFY writes spec_info.draft_token_num positions per req starting at the
        # current (un-bumped) seq_lens; extend_prefix_lens / extend_seq_lens are deliberately
        # NOT supplied because init_new does not populate them for this mode.
        spec_info = SimpleNamespace(draft_token_num=4)
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [6, 7], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([10, 14], dtype=torch.int32, device=self.device),
            is_target_verify=True,
            spec_info=spec_info,
        )
        plan = _make_static_plan_input(bs_capacity=4, device=self.device)
        plan.fill_from_forward_batch(forward_batch=fb)
        self.assertEqual(plan.prefix_lens[:2].tolist(), [10, 14])
        self.assertEqual(plan.extend_seq_lens[:2].tolist(), [4, 4])

    def test_plan_input_fill_from_forward_batch_draft_extend_v2(self):
        """Verify draft-extend-v2 batches derive prefix lengths from sequence lengths."""
        # DRAFT_EXTEND_V2 has seq_lens already bumped by the per-req draft refill length;
        # extend_prefix_lens is intentionally absent (cuda-graph replay does not set it). The
        # builder must derive prefix as seq_lens - extend_seq_lens.
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [4, 5], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([14, 18], dtype=torch.int32, device=self.device),
            extend_seq_lens=torch.tensor([4, 4], dtype=torch.int32, device=self.device),
            is_draft_extend_v2=True,
        )
        plan = _make_static_plan_input(bs_capacity=4, device=self.device)
        plan.fill_from_forward_batch(forward_batch=fb)
        self.assertEqual(plan.prefix_lens[:2].tolist(), [10, 14])
        self.assertEqual(plan.extend_seq_lens[:2].tolist(), [4, 4])

    def test_plan_input_fill_from_forward_batch_decode(self):
        """Verify decode batches populate one-token verification spans."""
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [1, 2, 3], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([4, 7, 1], dtype=torch.int32, device=self.device),
            is_extend=False,
        )
        plan = _make_static_plan_input(bs_capacity=4, device=self.device)
        plan.fill_from_forward_batch(forward_batch=fb)
        self.assertEqual(plan.prefix_lens[:3].tolist(), [3, 6, 0])
        self.assertEqual(plan.extend_seq_lens[:3].tolist(), [1, 1, 1])

    def test_decode_snapshot_matches_plan_with_tail_padding(self):
        from sglang.srt.kv_canary.runner.kernel_launcher import forward_inputs

        plan = PlanInput.allocate(bs_capacity=257, device=self.device)
        saved = torch.empty((2, 5), dtype=torch.int64, device=self.device)
        for dtype in (torch.int32, torch.int64):
            fb = make_forward_batch(self.device, is_extend=False)
            fb.input_ids = torch.tensor([7, 8], dtype=dtype, device=self.device)
            fb.positions = fb.positions.to(dtype)
            expected = PlanInput.allocate(bs_capacity=257, device=self.device)
            expected.fill_from_forward_batch(forward_batch=fb)
            for x in (plan.req_pool_indices, plan.prefix_lens, plan.extend_seq_lens):
                x.fill_(-777)
            plan.history_offsets.fill_(11)
            snapshot = forward_inputs(fb, saved, plan)
            fb.positions.zero_()
            fb.input_ids.zero_()
            fb.req_pool_indices.zero_()
            self.assertEqual(snapshot.input_ids.tolist(), [7, 8])
            self.assertEqual(
                snapshot.positions.tolist(), expected.prefix_lens[:2].tolist()
            )
            for key in ("prefix_lens", "extend_seq_lens", "req_pool_indices"):
                self.assertTrue(torch.equal(getattr(plan, key), getattr(expected, key)))
            self.assertTrue(torch.all(plan.history_offsets == 11))

    def test_replay_fill_preserves_live_history(self):
        plan = _make_static_plan_input(bs_capacity=4, device=self.device)
        plan.history_offsets.copy_(torch.tensor([0, 7, 16, 16, 16], device=self.device))
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [1, 2], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([10, 12], dtype=torch.int32, device=self.device),
            is_extend=False,
        )
        plan.fill_from_forward_batch(forward_batch=fb)
        self.assertEqual(plan.history_offsets.tolist(), [0, 7, 16, 16, 16])

    def test_plan_input_padding_dummy_sentinel(self):
        """Verify padding sentinel rows remain valid plan input entries."""
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [0, 5, 0], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([0, 3, 0], dtype=torch.int32, device=self.device),
            is_extend=False,
        )
        plan = _make_static_plan_input(bs_capacity=4, device=self.device)
        plan.fill_from_forward_batch(forward_batch=fb)
        self.assertEqual(plan.req_pool_indices[:3].tolist(), [0, 5, 0])
        self.assertEqual(plan.req_pool_indices.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
