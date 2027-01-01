from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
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
        input_ids=torch.empty(0, dtype=torch.int64, device=device),
        positions=torch.empty(0, dtype=torch.int64, device=device),
        out_cache_loc=torch.empty(0, dtype=torch.int64, device=device),
    )


class TestSelfUnitPlanInput(CustomTestCase):
    def setUp(self):
        self.device = DEFAULT_DEVICE

    def test_padded_idle_has_no_writes(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        plan = _make_static_plan_input(bs_capacity=2, device=self.device)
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

    def test_replay_fill_preserves_live_history(self):
        work = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=16,
            write_req_capacity=4,
            write_entry_capacity=2,
            device=self.device,
            history_capacity=16,
        )
        work.history_offsets.copy_(torch.tensor([0, 7, 16, 16, 16], device=self.device))
        fb = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor(
                [1, 2], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([10, 12], dtype=torch.int32, device=self.device),
            is_extend=False,
        )
        PlanInput.snapshot(fb, work)
        self.assertEqual(work.history_offsets.tolist(), [0, 7, 16, 16, 16])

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

    def test_snapshot_excludes_padding_and_rejects_incomplete_inputs(self):
        work = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=16,
            write_req_capacity=2,
            write_entry_capacity=8,
            device=self.device,
        )
        work.saved_inputs.fill_(-1)
        rows = torch.arange(16, device=self.device)
        fb = make_forward_batch(
            self.device,
            is_extend=True,
            extend_seq_lens=torch.tensor([3, 1], device=self.device),
            extend_prefix_lens=torch.tensor([0, 5], device=self.device),
            input_ids=rows + 200,
            positions=rows,
            out_cache_loc=rows + 10,
            global_num_token_non_padded_cpu=4,
        )
        fb.extend_num_tokens = 8  # DP pads to 8, then the graph bucket pads to 16.
        snap = PlanInput.snapshot(fb, work)
        for name in ("input_ids", "positions", "out_cache_loc"):
            with self.subTest(name=name):
                tensor = getattr(fb, name)
                self.assertTrue(torch.equal(getattr(snap, name), tensor[:4]))
                short = SimpleNamespace(**vars(fb))
                setattr(short, name, tensor[:3])
                with self.assertRaisesRegex(ValueError, name):
                    PlanInput.snapshot(short, work)
        self.assertTrue((work.saved_inputs[:, 4:] == -1).all().item())

        for count in (None, -1):
            fb.global_num_token_non_padded_cpu = count
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "live extend token count"),
            ):
                PlanInput.snapshot(fb, work)


if __name__ == "__main__":
    unittest.main()
