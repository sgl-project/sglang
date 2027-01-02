"""Partial capture must preserve the verifier's target distribution."""

import dataclasses
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")


class TestSpecSamplingMaskSubset(CustomTestCase):
    def test_partial_capture_matches_full_target_probabilities(self):
        batch_size, width, vocab = 8, 4, 1024
        device = "cuda"
        torch.manual_seed(42)
        logits = torch.randn((batch_size * width, vocab), device=device)
        greedy = torch.arange(batch_size, device=device) % 3 == 0
        tokens = logits.argmax(-1).reshape(batch_size, width)
        lengths = torch.arange(batch_size, device=device) % width + 1
        with get_context().override_server_args(
            tp_size=1, enable_deterministic_inference=True
        ):
            for seeded in (False, True):
                for rows, filtered, max_top_k in (
                    ([6, 1], False, 50),
                    ([2, 0], True, 50),
                    ([0, 1, 2, 3, 4], False, 50),
                    ([0, 2], False, None),
                ):
                    with self.subTest(
                        seeded=seeded, rows=rows, filtered=filtered, max_top_k=max_top_k
                    ):
                        draft = SimpleNamespace(
                            max_top_k=max_top_k, uniform_top_k_value=None
                        )
                        indices = torch.tensor(rows, device=device)
                        info = SamplingBatchInfo(
                            vocab_size=vocab,
                            device=device,
                            temperatures=torch.linspace(
                                0.6, 1.1, batch_size, device=device
                            )[:, None],
                            top_ks=torch.tensor(
                                [25, 50] * 4, device=device, dtype=torch.int32
                            ),
                            top_ps=torch.linspace(0.8, 1.0, batch_size, device=device),
                            min_ps=torch.zeros(batch_size, device=device),
                            sampling_seeds=(
                                torch.arange(batch_size, device=device)
                                if seeded
                                else None
                            ),
                            request_filtered_rows=(
                                torch.tensor([0], device=device) if filtered else None
                            ),
                            sampling_mask_batch_indices=indices,
                            sampling_support_logprobs_capture_indices=torch.arange(
                                0, len(rows), 2, device=device
                            ),
                            sampling_mask_top_ks=[
                                50 if i in rows else 1 for i in range(batch_size)
                            ],
                            facts=SamplingFacts(
                                need_top_k=True, need_top_p=True, seeded=seeded
                            ),
                        )
                        full_probs = build_speculative_verify_target_probs(
                            next_token_logits=logits,
                            sampling_info=info,
                            draft_token_num=width,
                            bs=batch_size,
                            max_top_k=max_top_k,
                        )
                        reference = SpeculativeSamplingMaskCapture(
                            target_probs=full_probs,
                            batch_indices=indices,
                            max_top_k=50,
                            greedy_mask=greedy,
                            support_capture_indices=info.sampling_support_logprobs_capture_indices,
                        )
                        capture = SpeculativeSamplingMaskCapture.from_logits(
                            info,
                            next_token_logits=logits,
                            draft_input=draft,
                            draft_token_num=width,
                            bs=batch_size,
                            greedy_mask=greedy,
                        )
                        compact = (
                            not filtered
                            and max_top_k is not None
                            and len(rows) * 2 <= batch_size
                        )
                        self.assertEqual(capture.target_probs_capture_order, compact)
                        expected = full_probs.index_select(0, indices)
                        actual = (
                            capture.target_probs
                            if compact
                            else capture.target_probs.index_select(0, indices)
                        )
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        full_output = reference.build_output(
                            accept_tokens=tokens, accept_lens=lengths
                        )
                        partial_output = capture.build_output(
                            accept_tokens=tokens, accept_lens=lengths
                        )
                        for field in dataclasses.fields(full_output):
                            torch.testing.assert_close(
                                getattr(partial_output, field.name),
                                getattr(full_output, field.name),
                                rtol=0,
                                atol=0,
                            )


if __name__ == "__main__":
    unittest.main()
