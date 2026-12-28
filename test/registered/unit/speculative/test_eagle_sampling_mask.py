"""Unit tests for EAGLE / EAGLE3 / NEXTN speculative sampling mask validation and capture."""

import math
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
from sglang.srt.runtime_context import get_exec, get_spec, publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_post_verify_graphs, eagle_utils
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    capture_eagle_greedy_sampling_mask,
    capture_eagle_sampling_mask_from_probs,
    validate_spec_sampling_mask_request,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_req(*, top_k: int = 8, min_p: float = 0.0):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(top_k=top_k, min_p=min_p),
    )


def _cpu_top_k_renorm_prob(probs: torch.Tensor, top_ks: torch.Tensor) -> torch.Tensor:
    """Pure-torch equivalent of FlashInfer top_k_renorm_prob (keeps all entries tied at cutoff)."""
    out = torch.zeros_like(probs)
    for row in range(probs.shape[0]):
        k = min(int(top_ks[row].item()), probs.shape[-1])
        sorted_vals, _ = torch.sort(probs[row], descending=True)
        cutoff = sorted_vals[k - 1]
        kept = torch.where(
            probs[row] >= cutoff, probs[row], torch.zeros_like(probs[row])
        )
        out[row] = kept / kept.sum()
    return out


def _cpu_top_p_renorm_prob(probs: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    """Pure-torch equivalent of top_p_renorm_prob."""
    out = torch.zeros_like(probs)
    for row in range(probs.shape[0]):
        p = float(top_ps[row].item())
        if p >= 1.0:
            out[row] = probs[row]
            continue
        sorted_vals, sorted_idx = torch.sort(probs[row], descending=True)
        csum = torch.cumsum(sorted_vals, dim=-1)
        keep = (csum - sorted_vals) < p
        keep[0] = True
        kept = torch.zeros_like(probs[row])
        kept.scatter_(
            0, sorted_idx, torch.where(keep, sorted_vals, torch.zeros_like(sorted_vals))
        )
        out[row] = kept / kept.sum()
    return out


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

    def test_rejects_unbounded_top_k_all(self):
        for algo_name in ("EAGLE", "EAGLE3", "NEXTN"):
            algo = SpeculativeAlgorithm.from_string(algo_name)
            with self.subTest(algorithm=algo_name):
                err = validate_spec_sampling_mask_request(
                    _make_req(top_k=TOP_K_ALL), algo
                )
                self.assertIsNotNone(err)
                self.assertIn("finite top_k", err)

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
    def setUp(self):
        super().setUp()
        reset_context()
        publish(ServerArgs(model_path="dummy", sampling_mask_max_tokens=4), role="test")
        self.addCleanup(reset_context)

    def _run_real_eagle_sample(
        self,
        *,
        logits: torch.Tensor,
        sampling_info,
        batch_sampling_info=None,
        sampled_token_for_row0: int = 2,
        vocab_shard=None,
        full_logits: torch.Tensor | None = None,
    ):
        bs, draft_token_num = 2, 2
        verify_input = SimpleNamespace(
            draft_token=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
            draft_token_num=draft_token_num,
            max_tree_depth=2,
            retrieve_index=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
            retrieve_next_token=torch.tensor([[1, -1], [1, -1]], dtype=torch.int32),
            retrieve_next_sibling=torch.tensor([[-1, -1], [-1, -1]], dtype=torch.int32),
            tree_topk=1,
            draft_probs=None,
            custom_mask=None,
            positions=None,
        )
        gather_calls = {"count": 0}
        logits_layout = (
            SimpleNamespace(kind="vocab", vocab=vocab_shard)
            if vocab_shard is not None
            else None
        )
        logits_output = SimpleNamespace(
            next_token_logits=logits,
            next_token_logits_layout=logits_layout,
            sampling_mask_output=None,
        )

        def gather_vocab_shard():
            gather_calls["count"] += 1
            gathered = full_logits if full_logits is not None else logits
            logits_output.next_token_logits = gathered
            logits_output.next_token_logits_layout = None
            return gathered

        logits_output.gather_vocab_shard = gather_vocab_shard
        batch = SimpleNamespace(
            device=torch.device("cpu"),
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([10, 12], dtype=torch.int32),
            sampling_info=(
                sampling_info if batch_sampling_info is None else batch_sampling_info
            ),
            return_logprob=False,
        )

        def fake_tree_sampler(
            *,
            predicts,
            accept_index,
            accept_token_num,
            target_probs,
            **kwargs,
        ):
            # Row 0 accepts position 0 with `sampled_token_for_row0` (e.g. tied token 2).
            predicts[0] = sampled_token_for_row0
            accept_index[0, 0] = 0
            accept_index[0, 1] = -1
            accept_token_num[0] = 0
            # Row 1 accepts position 2 with token 0.
            predicts[2] = 0
            accept_index[1, 0] = 2
            accept_index[1, 1] = -1
            accept_token_num[1] = 0

        fake_tp = SimpleNamespace(world_size=1, device_group=None)
        fake_parallel = SimpleNamespace(tp_group=fake_tp, attn_tp_group=fake_tp)

        with (
            patch.object(eagle_utils, "_is_cpu", False),
            patch.object(eagle_utils, "_is_hip", False),
            patch.object(eagle_utils, "_is_xpu", False),
            patch.object(eagle_utils, "_is_cuda", False),
            patch.object(
                eagle_utils,
                "sampling_softmax",
                side_effect=lambda x, temperatures, rows_per_request: torch.softmax(
                    x.float()
                    / torch.repeat_interleave(temperatures, rows_per_request, dim=0),
                    dim=-1,
                ),
            ),
            patch.object(
                eagle_utils, "top_k_renorm_prob", side_effect=_cpu_top_k_renorm_prob
            ),
            patch.object(
                eagle_utils, "top_p_renorm_prob", side_effect=_cpu_top_p_renorm_prob
            ),
            patch.object(
                eagle_utils,
                "tree_speculative_sampling_target_only",
                side_effect=fake_tree_sampler,
            ),
            patch.object(
                eagle_utils.multi_cta_verify_sampling, "applies", return_value=False
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel", return_value=fake_parallel
            ),
        ):
            result = eagle_utils.eagle_sample(
                verify_input,
                batch,
                logits_output,
                logits,
                sampling_info,
                watermark=False,
            )
        return result, logits_output, gather_calls["count"]

    def test_real_eagle_verifier_preserves_tied_cutoff_and_honors_mask_cap(self):
        """With top_k=2 on [0.4, 0.2, 0.2, 0.1, 0.1], dense verify keeps both tied entries (0.2, 0.2)."""
        probs_row = torch.tensor([0.4, 0.2, 0.2, 0.1, 0.1], dtype=torch.float32)
        logits_row = torch.log(probs_row)
        logits = logits_row.unsqueeze(0).repeat(4, 1)

        sampling_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([0], dtype=torch.long),
            sampling_mask_top_ks=[2, 1],
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0], dtype=torch.long
            ),
            facts=SamplingFacts(all_greedy=False, need_top_k=True, need_top_p=False),
            temperatures=torch.tensor([[1.0], [1.0]], dtype=torch.float32),
            top_ks=torch.tensor([2, 1], dtype=torch.int32),
            top_ps=torch.tensor([1.0, 1.0], dtype=torch.float32),
            min_ps=torch.tensor([0.0, 0.0], dtype=torch.float32),
            sampling_seeds=None,
            grammars=None,
            penalties=None,
        )

        # Case 1: cap=4 >= 3 tied support entries -> keeps all 3 entries {0, 1, 2}, OK status,
        # and exact renormalized logprob log(0.2 / (0.4 + 0.2 + 0.2)) = log(0.25) for tied token 2.
        _, logits_output, _ = self._run_real_eagle_sample(
            logits=logits, sampling_info=sampling_info, sampled_token_for_row0=2
        )
        out = logits_output.sampling_mask_output
        self.assertIsNotNone(out)
        self.assertEqual(out.num_accept_tokens.tolist(), [1])
        self.assertEqual(out.lengths[0, 0].item(), 3)
        self.assertEqual(out.statuses[0, 0].item(), int(SamplingMaskStatus.OK))
        self.assertEqual(set(out.token_ids[0, 0, :3].tolist()), {0, 1, 2})
        self.assertAlmostEqual(
            out.selected_logprobs[0, 0].item(), math.log(0.25), places=5
        )
        torch.testing.assert_close(
            out.support_logprobs[0, 0, :3].exp().sum(),
            torch.tensor(1.0),
            atol=1e-5,
            rtol=1e-5,
        )

        # Case 2: cap=2 < 3 tied support entries -> marks OVERFLOW and caps packed width at 2.
        with get_exec().features.override(sampling_mask_max_tokens=2):
            _, logits_output_ovf, _ = self._run_real_eagle_sample(
                logits=logits, sampling_info=sampling_info, sampled_token_for_row0=2
            )
        out_ovf = logits_output_ovf.sampling_mask_output
        self.assertEqual(out_ovf.token_ids.shape[-1], 2)
        self.assertEqual(out_ovf.lengths[0, 0].item(), 2)
        self.assertEqual(
            out_ovf.statuses[0, 0].item(), int(SamplingMaskStatus.OVERFLOW)
        )

    def test_adjusted_sampling_info_not_double_filtered_for_synthid(self):
        """When verify.adjust cleared top_p (SynthID), mask capture uses the adjusted sampling_info."""
        probs_row = torch.tensor([0.6, 0.25, 0.15, 0.0, 0.0], dtype=torch.float32)
        logits = torch.log(probs_row.clamp_min(1e-20)).unsqueeze(0).repeat(4, 1)

        # Original batch.sampling_info had top_p=0.5 (which would cut off tokens 1 and 2).
        raw_batch_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([0], dtype=torch.long),
            sampling_mask_top_ks=[3, 1],
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0], dtype=torch.long
            ),
            facts=SamplingFacts(all_greedy=False, need_top_k=True, need_top_p=True),
            temperatures=torch.tensor([[1.0], [1.0]], dtype=torch.float32),
            top_ks=torch.tensor([3, 1], dtype=torch.int32),
            top_ps=torch.tensor([0.5, 1.0], dtype=torch.float32),
            min_ps=torch.tensor([0.0, 0.0], dtype=torch.float32),
            sampling_seeds=None,
        )
        # Adjusted sampling_info from verify.adjust already applied top_p and cleared need_top_p.
        adjusted_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([0], dtype=torch.long),
            sampling_mask_top_ks=[3, 1],
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0], dtype=torch.long
            ),
            facts=SamplingFacts(all_greedy=False, need_top_k=True, need_top_p=False),
            temperatures=torch.tensor([[1.0], [1.0]], dtype=torch.float32),
            top_ks=torch.tensor([3, 1], dtype=torch.int32),
            top_ps=torch.tensor([1.0, 1.0], dtype=torch.float32),
            min_ps=torch.tensor([0.0, 0.0], dtype=torch.float32),
            sampling_seeds=None,
        )

        _, logits_output, _ = self._run_real_eagle_sample(
            logits=logits,
            sampling_info=adjusted_info,
            batch_sampling_info=raw_batch_info,
            sampled_token_for_row0=2,
        )
        out = logits_output.sampling_mask_output
        self.assertIsNotNone(out)
        self.assertEqual(out.lengths[0, 0].item(), 3)
        self.assertEqual(out.statuses[0, 0].item(), int(SamplingMaskStatus.OK))
        self.assertAlmostEqual(
            out.selected_logprobs[0, 0].item(), math.log(0.15), places=5
        )

    def test_vocab_shard_gathered_for_filtered_mask_and_captured_from_full_vocab(self):
        """TP vocab shard is gathered for non-greedy masks so tokens on other ranks stay in bounds."""
        local_shard = torch.zeros(4, 3, dtype=torch.float32)
        full_probs = torch.tensor(
            [0.05, 0.05, 0.1, 0.1, 0.35, 0.35], dtype=torch.float32
        )
        full_logits = torch.log(full_probs).unsqueeze(0).repeat(4, 1)
        sampling_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([0], dtype=torch.long),
            sampling_mask_top_ks=[2, 1],
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0], dtype=torch.long
            ),
            facts=SamplingFacts(all_greedy=False, need_top_k=True, need_top_p=False),
            temperatures=torch.tensor([[1.0], [1.0]], dtype=torch.float32),
            top_ks=torch.tensor([2, 1], dtype=torch.int32),
            top_ps=torch.tensor([1.0, 1.0], dtype=torch.float32),
            min_ps=torch.tensor([0.0, 0.0], dtype=torch.float32),
            sampling_seeds=None,
        )

        # Sample token 5 (outside local shard width 3) — must gather full vocab and succeed.
        _, logits_output, gather_count = self._run_real_eagle_sample(
            logits=local_shard,
            sampling_info=sampling_info,
            sampled_token_for_row0=5,
            vocab_shard=SimpleNamespace(start=0, end=3),
            full_logits=full_logits,
        )
        self.assertEqual(gather_count, 1)
        out = logits_output.sampling_mask_output
        self.assertIsNotNone(out)
        self.assertEqual(out.statuses[0, 0].item(), int(SamplingMaskStatus.OK))
        self.assertEqual(set(out.token_ids[0, 0, :2].tolist()), {4, 5})
        self.assertAlmostEqual(
            out.selected_logprobs[0, 0].item(), math.log(0.5), places=5
        )

    def test_post_verify_graph_keeps_greedy_masks_and_handles_missing_attr(self):
        """All-greedy mask batches keep CUDA graphs and sharded sampling; missing attr never raises."""
        graphs = eagle_post_verify_graphs.EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(),
            simulated_acc_len_rng=torch.Generator(),
        )
        verify_input = SimpleNamespace(
            topk=1, draft_probs=None, draft_token_num=4, max_tree_depth=4
        )
        sharded_logits = SimpleNamespace(
            next_token_logits=torch.zeros(4, 8),
            next_token_logits_layout=SimpleNamespace(kind="vocab"),
        )

        # 1. Greedy batch without sampling_mask_batch_indices attribute (graph warmup / test fixture).
        batch_no_attr = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            hisparse_coordinator=None,
            return_logprob=False,
            seq_lens=torch.tensor([10]),
            mamba_track_indices=None,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(all_greedy=True),
            ),
        )
        self.assertIsNotNone(
            graphs._key(batch_no_attr, verify_input, sharded_logits, True, None)
        )
        self.assertFalse(
            eagle_utils._needs_mask_target_probs(batch_no_attr.sampling_info)
        )

        # 2. All-greedy batch WITH greedy mask request keeps graph replay even when vocab-sharded.
        batch_greedy_mask = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            hisparse_coordinator=None,
            return_logprob=False,
            seq_lens=torch.tensor([10]),
            mamba_track_indices=None,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(all_greedy=True),
                sampling_mask_batch_indices=torch.tensor([0]),
            ),
        )
        self.assertIsNotNone(
            graphs._key(batch_greedy_mask, verify_input, sharded_logits, True, None)
        )
        self.assertFalse(
            eagle_utils._needs_mask_target_probs(batch_greedy_mask.sampling_info)
        )

        # 3. Non-greedy batch WITH mask falls back to eager and logs once.
        batch_filtered_mask = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            hisparse_coordinator=None,
            return_logprob=False,
            seq_lens=torch.tensor([10]),
            mamba_track_indices=None,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(all_greedy=False, need_top_k=True),
                sampling_mask_batch_indices=torch.tensor([0]),
            ),
        )
        with (
            patch.object(
                eagle_post_verify_graphs, "_LOGGED_MASK_GRAPH_FALLBACK", False
            ),
            patch.object(eagle_post_verify_graphs.logger, "info") as mock_info,
        ):
            self.assertIsNone(
                graphs._key(
                    batch_filtered_mask, verify_input, sharded_logits, True, None
                )
            )
            self.assertIsNone(
                graphs._key(
                    batch_filtered_mask, verify_input, sharded_logits, True, None
                )
            )
            mock_info.assert_called_once()

    def test_greedy_mask_capture_reads_no_logits_and_mixed_from_probs(self):
        """Greedy capture never touches logits; mixed from_probs overrides greedy rows cleanly."""
        # Greedy path with next_token_logits=None proves zero logits read or copy.
        accept_index = torch.tensor([[0, 1, -1], [3, 4, 5]], dtype=torch.int32)
        accept_lens = torch.tensor([2, 3], dtype=torch.int32)
        predict = torch.tensor([7, 8, -1, 1, 2, 3], dtype=torch.int32)
        greedy_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([1], dtype=torch.long),
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0], dtype=torch.long
            ),
        )
        logits_output = SimpleNamespace(
            next_token_logits=None, sampling_mask_output=None
        )
        capture_eagle_greedy_sampling_mask(
            greedy_info, logits_output, predict, accept_index, accept_lens
        )
        out = logits_output.sampling_mask_output
        self.assertIsNotNone(out)
        self.assertEqual(out.num_accept_tokens.tolist(), [3])
        self.assertEqual(out.token_ids[0, :, 0].tolist(), [1, 2, 3])
        self.assertEqual(out.lengths[0].tolist(), [1, 1, 1])
        torch.testing.assert_close(out.selected_logprobs[0], torch.zeros(3))
        torch.testing.assert_close(out.support_logprobs[0, :, 0], torch.zeros(3))

        # Mixed batch via capture_eagle_sampling_mask_from_probs (row 0 filtered, row 1 greedy).
        probs = torch.zeros(2, 3, 6, dtype=torch.float32)
        probs[0, 0] = torch.tensor([0.0, 0.25, 0.5, 0.25, 0.0, 0.0])
        probs[0, 1] = torch.tensor([0.0, 0.0, 0.2, 0.0, 0.5, 0.3])
        probs[1, :] = 1.0 / 6.0
        mixed_predict = torch.tensor([2, 4, -1, 5, 0, 3], dtype=torch.int32)
        mixed_info = SimpleNamespace(
            sampling_mask_batch_indices=torch.tensor([0, 1], dtype=torch.long),
            sampling_mask_top_ks=[3, 1],
            sampling_support_logprobs_capture_indices=torch.tensor(
                [0, 1], dtype=torch.long
            ),
            top_ks=torch.tensor([3, 1], dtype=torch.int32),
        )
        mixed_out = SimpleNamespace(sampling_mask_output=None)
        capture_eagle_sampling_mask_from_probs(
            sampling_info=mixed_info,
            logits_output=mixed_out,
            target_probs=probs,
            predict=mixed_predict,
            accept_index=accept_index,
            accept_lens=accept_lens,
        )
        m = mixed_out.sampling_mask_output
        self.assertEqual(m.num_accept_tokens.tolist(), [2, 3])
        self.assertEqual(m.lengths[0, :2].tolist(), [3, 3])
        self.assertEqual(m.lengths[1].tolist(), [1, 1, 1])
        self.assertEqual(m.token_ids[1, :, 0].tolist(), [5, 0, 3])
        torch.testing.assert_close(m.selected_logprobs[1], torch.zeros(3))
        self.assertEqual(m.statuses[0, 2].item(), int(SamplingMaskStatus.OK))


if __name__ == "__main__":
    unittest.main()
