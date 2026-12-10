"""Unit tests for PLE state commit after MTP verify in AscendHybridLinearAttnBackend (#55586)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")
maybe_stub_modules("torch_npu", "sgl_kernel_npu")


class TestNpuHybridPleCommit(unittest.TestCase):
    def _run_commit(self, *, stable_rows: bool):
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as mod,
        )

        backend = mod.AscendHybridLinearAttnBackend.__new__(
            mod.AscendHybridLinearAttnBackend
        )
        mamba_caches = SimpleNamespace(
            conv=torch.zeros(1, 4, 6, 16),
            temporal=torch.zeros(1, 4, 2, 4, 4),
            intermediate_ssm=torch.zeros(1, 4, 3, 2, 4, 4),
        )
        backend.linear_attn_backend = SimpleNamespace(
            state_pool=SimpleNamespace(
                get_speculative_mamba2_params_all_layers=lambda: mamba_caches
            )
        )
        ple_spy = MagicMock()
        backend._update_ple_state_after_mtp_verify = ple_spy

        last_correct = torch.tensor([1, 2], dtype=torch.int32)
        track_indices = torch.tensor([2, 3], dtype=torch.int32)
        steps_to_track = torch.tensor([0, -1], dtype=torch.int32)
        req_pool_indices = torch.tensor([10, 11, 12], dtype=torch.int32)
        state_slots = SimpleNamespace(
            working=torch.tensor([0, 1], dtype=torch.int32),
            track=track_indices,
        )

        with (
            patch.object(
                mod, "pp_spec_stable_rows_enabled", return_value=stable_rows
            ),
            patch.object(mod, "move_intermediate_cache"),
            patch.object(mod, "conv_state_rollback"),
        ):
            backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct,
                mamba_track_indices=track_indices,
                mamba_steps_to_track=steps_to_track,
                model=None,
                req_pool_indices=req_pool_indices,
                state_slots=state_slots,
            )
        return ple_spy, state_slots.working, last_correct, track_indices, steps_to_track

    def test_commits_ple_state_without_stable_rows(self):
        ple_spy, working, last_correct, track_idx, steps = self._run_commit(
            stable_rows=False
        )
        ple_spy.assert_called_once()
        args = ple_spy.call_args.args
        self.assertTrue(torch.equal(args[0], working))
        self.assertIs(args[1], last_correct)
        self.assertEqual(args[2].tolist(), track_idx.tolist())
        self.assertEqual(args[3].tolist(), steps.tolist())
        self.assertIsNone(args[4])

    def test_commits_ple_state_with_stable_rows_slices_req_pool_indices(self):
        ple_spy, working, last_correct, track_idx, steps = self._run_commit(
            stable_rows=True
        )
        ple_spy.assert_called_once()
        args = ple_spy.call_args.args
        self.assertTrue(torch.equal(args[0], working))
        self.assertEqual(args[4].tolist(), [10, 11])


if __name__ == "__main__":
    unittest.main()
