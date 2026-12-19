"""Exercise the plain greedy path and the decisions that must bypass it."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import greedy_verify
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestGreedyVerify(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v41")
        )
        runner = SimpleNamespace(model_config=config)
        self.group = SimpleNamespace(world_size=2, rank_in_group=1, broadcast=Mock())
        self.sync = SpecTpSync(self.group)
        self.executor = dspark_verify.TargetVerifyExecutor(
            target_worker=SimpleNamespace(model_runner=runner),
            gamma=2,
            verify_num_draft_tokens=3,
            model_runner=runner,
            tp_sync=self.sync,
        )
        self.predictions = torch.tensor([[1, 5, 3], [2, 3, 4]])
        self.inputs = dict(
            folded_accept=False,
            bs=2,
            verify_ids_2d=torch.tensor([[0, 1, 3], [1, 2, 3]]),
            target_logits=torch.nn.functional.one_hot(
                self.predictions.flatten(), 8
            ).float(),
            draft_block=SimpleNamespace(greedy_mask=None),
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
            draft_input=None,
            layout=None,
            prefix_lens=torch.tensor([11, 13]),
            draft_tokens=torch.tensor([[1, 3], [2, 3]]),
        )
        self.enterContext(patch.object(dspark_verify, "_is_npu", True))
        self.kernel = Mock(
            return_value=(
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([5, 4]),
                torch.zeros(2, dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
                torch.tensor([13, 16]),
                torch.tensor([[1, 5, 0], [2, 3, 4]]),
            )
        )
        self.resolve = self.enterContext(
            patch.object(greedy_verify, "get_dsv41_fused_op", return_value=self.kernel)
        )

    def test_matches_plain_accept_with_missing_wheel(self):
        with patch.object(self.sync, "enabled", return_value=False):
            result = self.executor.accept_and_finalize(**self.inputs)
            self.kernel.assert_called_once()
            torch.testing.assert_close(self.kernel.call_args.args[1], self.predictions)
            self.resolve.return_value = None
            expected = self.executor.accept_and_finalize(**self.inputs)
        for field in (
            "num_correct_drafts",
            "bonus_tokens",
            "cap_trim_lens",
            "accept_lens",
            "new_seq_lens",
            "tokens",
        ):
            torch.testing.assert_close(getattr(result, field), getattr(expected, field))
        torch.testing.assert_close(
            result.first_row_only(torch.tensor([1])).new_seq_lens,
            torch.tensor([13, 14]),
        )

    def test_sync_can_be_required_after_construction(self):
        self.sync.require(SpecTpSyncSite.DSPARK_ACCEPT_GREEDY)
        self.executor.accept_and_finalize(**self.inputs)
        self.resolve.assert_not_called()
        broadcasts = [
            call.args[0].tolist() for call in self.group.broadcast.call_args_list
        ]
        self.assertEqual(broadcasts, [[1, 2], [5, 4], [0, 0]])

    def test_folded_ragged_simulated_sampled_and_other_models(self):
        self.executor.verify_epilogue = Mock()
        with (
            patch.object(self.sync, "enabled", return_value=False),
            patch.object(
                dspark_verify,
                "accept_draft_tokens",
                return_value=self.kernel.return_value[:3],
            ) as standard,
            patch.object(dspark_verify, "build_block_accept"),
        ):
            for overrides in (
                dict(folded_accept=True),
                dict(layout=Mock()),
                dict(simulate_bonus_sampling_info=Mock()),
                dict(
                    sampling_info=SimpleNamespace(
                        facts=SimpleNamespace(all_greedy=False)
                    )
                ),
            ):
                self.executor.accept_and_finalize(**dict(self.inputs, **overrides))
            self.executor._simulated_num_correct_drafts = torch.tensor(1)
            self.executor.accept_and_finalize(**self.inputs)
            self.executor._simulated_num_correct_drafts = None
            self.executor._target_is_dsv41 = False
            self.executor.accept_and_finalize(**self.inputs)
        self.assertEqual(standard.call_count, 5)
        self.executor.verify_epilogue.read_accept.assert_called_once_with(2)
        self.resolve.assert_not_called()

    def test_bad_layout_does_not_select_tokens(self):
        inputs = self.inputs
        for logits in (None, inputs["target_logits"][:-1]):
            self.assertIsNone(
                greedy_verify.try_greedy_verify(
                    inputs["verify_ids_2d"],
                    logits,
                    inputs["draft_tokens"],
                    inputs["prefix_lens"],
                )
            )
        self.resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
