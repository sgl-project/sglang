"""Unit tests for EAGLE / EAGLE3 / NEXTN speculative sampling mask validation and capture."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_spec, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    capture_eagle_sampling_mask,
    validate_spec_sampling_mask_request,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_req(*, top_k: int = 8, min_p: float = 0.0):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(top_k=top_k, min_p=min_p),
    )


class TestEagleSamplingMaskValidation(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_accepts_eagle_eagle3_nextn_with_exact_thresholds(self):
        for algo_name in ("EAGLE", "EAGLE3", "NEXTN"):
            algo = SpeculativeAlgorithm.from_string(algo_name)
            with (
                self.subTest(algorithm=algo_name),
                patch.object(eagle_utils, "_is_cpu", False),
                patch.object(eagle_utils, "_is_hip", False),
                patch.object(eagle_utils, "_is_xpu", False),
                get_spec().override(
                    speculative_accept_threshold_single=1.0,
                    speculative_accept_threshold_acc=1.0,
                ),
                envs.SGLANG_SIMULATE_ACC_LEN.override(0),
            ):
                self.assertIsNone(
                    validate_spec_sampling_mask_request(_make_req(), algo)
                )

    def test_rejects_non_greedy_when_eagle_verify_forces_greedy(self):
        algo = SpeculativeAlgorithm.from_string("EAGLE3")
        forced_greedy_cases = [
            ("cpu", True, False, False, False),
            ("xpu", False, False, True, False),
            ("hip_no_rejection_sampling", False, True, False, False),
        ]
        for label, cpu, hip, xpu, use_rs in forced_greedy_cases:
            with (
                self.subTest(case=label),
                patch.object(eagle_utils, "_is_cpu", cpu),
                patch.object(eagle_utils, "_is_hip", hip),
                patch.object(eagle_utils, "_is_xpu", xpu),
                get_spec().override(
                    speculative_accept_threshold_single=1.0,
                    speculative_accept_threshold_acc=1.0,
                    speculative_use_rejection_sampling=use_rs,
                ),
                envs.SGLANG_SIMULATE_ACC_LEN.override(0),
            ):
                err = validate_spec_sampling_mask_request(_make_req(top_k=8), algo)
                self.assertIsNotNone(err)
                self.assertIn("sampling verification support", err)
                # Greedy requests (top_k == 1) still match greedy verification.
                self.assertIsNone(
                    validate_spec_sampling_mask_request(_make_req(top_k=1), algo)
                )

        # HIP with rejection sampling routes through the Triton sampler and allows non-greedy.
        with (
            self.subTest(case="hip_with_rejection_sampling"),
            patch.object(eagle_utils, "_is_cpu", False),
            patch.object(eagle_utils, "_is_hip", True),
            patch.object(eagle_utils, "_is_xpu", False),
            get_spec().override(
                speculative_accept_threshold_single=1.0,
                speculative_accept_threshold_acc=1.0,
                speculative_use_rejection_sampling=True,
            ),
            envs.SGLANG_SIMULATE_ACC_LEN.override(0),
        ):
            self.assertIsNone(
                validate_spec_sampling_mask_request(_make_req(top_k=8), algo)
            )

    def test_rejects_relaxed_thresholds_min_p_simulated_acc_and_unsupported_algos(self):
        for algo_name in ("EAGLE", "EAGLE3", "NEXTN"):
            algo = SpeculativeAlgorithm.from_string(algo_name)
            with (
                self.subTest(case=f"{algo_name}_threshold_single"),
                get_spec().override(
                    speculative_accept_threshold_single=0.8,
                    speculative_accept_threshold_acc=1.0,
                ),
                envs.SGLANG_SIMULATE_ACC_LEN.override(0),
            ):
                err = validate_spec_sampling_mask_request(_make_req(), algo)
                self.assertIsNotNone(err)
                self.assertIn("thresholds of 1.0", err)

            with (
                self.subTest(case=f"{algo_name}_threshold_acc"),
                get_spec().override(
                    speculative_accept_threshold_single=1.0,
                    speculative_accept_threshold_acc=0.5,
                ),
                envs.SGLANG_SIMULATE_ACC_LEN.override(0),
            ):
                err = validate_spec_sampling_mask_request(_make_req(), algo)
                self.assertIsNotNone(err)
                self.assertIn("thresholds of 1.0", err)

            with (
                self.subTest(case=f"{algo_name}_min_p"),
                get_spec().override(
                    speculative_accept_threshold_single=1.0,
                    speculative_accept_threshold_acc=1.0,
                ),
                envs.SGLANG_SIMULATE_ACC_LEN.override(0),
            ):
                err = validate_spec_sampling_mask_request(_make_req(min_p=0.05), algo)
                self.assertIsNotNone(err)
                self.assertIn("min_p", err)

            with (
                self.subTest(case=f"{algo_name}_simulate_acc"),
                get_spec().override(
                    speculative_accept_threshold_single=1.0,
                    speculative_accept_threshold_acc=1.0,
                ),
                envs.SGLANG_SIMULATE_ACC_LEN.override(2),
            ):
                err = validate_spec_sampling_mask_request(_make_req(), algo)
                self.assertIsNotNone(err)
                self.assertIn("simulated", err)

        for unsupported in (
            SpeculativeAlgorithm.FROZEN_KV_MTP,
            SpeculativeAlgorithm.STANDALONE,
            SpeculativeAlgorithm.NGRAM,
            SpeculativeAlgorithm.DFLY,
        ):
            with self.subTest(unsupported=unsupported.name):
                err = validate_spec_sampling_mask_request(_make_req(), unsupported)
                self.assertIsNotNone(err)
                self.assertIn("not supported", err)


class TestCaptureEagleSamplingMask(CustomTestCase):
    def test_variable_accept_lens_with_padding_and_mixed_greedy_filtered_rows(self):
        """Captures masks for mixed greedy + filtered EAGLE rows with -1 accept_index padding."""
        vocab_size = 6
        # Flat verify logits: 9 candidate rows [9, vocab_size]
        torch.manual_seed(0)
        verify_logits = torch.randn(9, vocab_size, dtype=torch.float32)

        # Row 0: filtered (top_k=3), accepts 2 tokens (indices 0, 1; padded with -1)
        # Row 1: did not request sampling mask, accepts 1 token (index 3; padded with -1, -1)
        # Row 2: greedy (top_k=1), accepts 3 tokens (indices 6, 7, 8)
        accept_index = torch.tensor(
            [
                [0, 1, -1],
                [3, -1, -1],
                [6, 7, 8],
            ],
            dtype=torch.int32,
        )
        accept_lens = torch.tensor([2, 1, 3], dtype=torch.int32)
        # Include -1 in unaccepted flat slots (e.g. slot 2, 4, 5) to verify padding safety.
        predict = torch.tensor([2, 4, -1, 1, -1, -1, 5, 0, 3], dtype=torch.int32)

        sampling_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([0, 2], dtype=torch.long),
            sampling_mask_top_ks=[3, 1],
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0, 1], dtype=torch.long
            ),
            facts=SimpleNamespace(all_greedy=False),
            top_ks=torch.tensor([3, 4, 1], dtype=torch.int32),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            sampling_info=sampling_info,
            seq_lens=torch.tensor([10, 12, 14], dtype=torch.int32),
        )
        logits_output = SimpleNamespace(
            next_token_logits=verify_logits,
            sampling_mask_output=None,
        )

        # Deterministic pure-torch top-k target_probs builder to stay CPU-only.
        def fake_build_target_probs(
            *,
            next_token_logits,
            sampling_info,
            draft_token_num,
            bs,
            max_top_k,
            uniform_top_k_value,
        ):
            probs = torch.softmax(next_token_logits, dim=-1).view(
                bs, draft_token_num, vocab_size
            )
            # Apply top_k=3 on row 0 so support_lens == 3 and probabilities renormalize.
            top_vals, top_idx = torch.topk(probs[0], k=3, dim=-1)
            row0 = torch.zeros_like(probs[0])
            row0.scatter_(-1, top_idx, top_vals / top_vals.sum(dim=-1, keepdim=True))
            out = probs.clone()
            out[0] = row0
            return out

        # Make sure row 0's accepted tokens (2 and 4) are in row 0's top-3 at positions 0 and 1.
        verify_logits[0] = torch.tensor([-5.0, 1.0, 3.0, 2.0, -4.0, -6.0])
        verify_logits[1] = torch.tensor([-5.0, -4.0, 1.5, -6.0, 3.5, 2.5])

        with patch(
            "sglang.srt.speculative.spec_sampling_mask.build_speculative_verify_target_probs",
            side_effect=fake_build_target_probs,
        ):
            capture_eagle_sampling_mask(
                batch, logits_output, predict, accept_index, accept_lens
            )

        out = logits_output.sampling_mask_output
        self.assertIsNotNone(out)
        self.assertEqual(out.num_accept_tokens.tolist(), [2, 3])
        # Row 0 (filtered): top-3 support for accepted positions 0 and 1, finite logprobs.
        self.assertEqual(out.lengths[0, :2].tolist(), [3, 3])
        self.assertEqual(
            out.statuses[0, :2].tolist(),
            [int(SamplingMaskStatus.OK), int(SamplingMaskStatus.OK)],
        )
        self.assertTrue(torch.isfinite(out.selected_logprobs[0, :2]).all())
        row0_probs_sum = out.support_logprobs[0, :2].exp().sum(dim=-1)
        torch.testing.assert_close(row0_probs_sum, torch.ones(2), atol=1e-6, rtol=1e-6)

        # Row 1 in output corresponds to batch row 2 (greedy): length 1, logprob 0.0, exact tokens [5, 0, 3].
        self.assertEqual(out.lengths[1].tolist(), [1, 1, 1])
        self.assertEqual(out.token_ids[1, :, 0].tolist(), [5, 0, 3])
        torch.testing.assert_close(
            out.selected_logprobs[1], torch.zeros(3), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            out.support_logprobs[1, :, 0], torch.zeros(3), atol=0.0, rtol=0.0
        )

    def test_no_op_when_idle_or_no_mask_requested(self):
        logits_output = SimpleNamespace(
            next_token_logits=torch.zeros(2, 4),
            sampling_mask_output=None,
        )
        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            sampling_info=SimpleNamespace(
                sampling_mask_batch_indices=torch.tensor([0])
            ),
            seq_lens=torch.tensor([1]),
        )
        capture_eagle_sampling_mask(
            idle_batch,
            logits_output,
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1, 2, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        )
        self.assertIsNone(logits_output.sampling_mask_output)

        no_mask_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            sampling_info=SimpleNamespace(sampling_mask_batch_indices=None),
            seq_lens=torch.tensor([1]),
        )
        capture_eagle_sampling_mask(
            no_mask_batch,
            logits_output,
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1, 2, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        )
        self.assertIsNone(logits_output.sampling_mask_output)


if __name__ == "__main__":
    unittest.main()
