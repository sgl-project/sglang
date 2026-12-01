"""CPU-only tests for Ascend sampling dispatch and mask export contracts."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.logits_processor import LogitsProcessorOutput, SamplingMaskStatus
from sglang.srt.layers.sampler import Sampler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestAscendSamplerDispatch(unittest.TestCase):
    def test_cp_broadcast_precedes_logprob_lookup(self):
        sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.output_logprob_processor = sampler_module.OutputLogprobProcessor()
        logits = torch.tensor([[3.0, 1.0]])
        output = LogitsProcessorOutput(next_token_logits=logits)
        info = SimpleNamespace(
            is_all_greedy=True,
            grammars=None,
            sampling_mask_batch_indices=None,
            sampling_support_logprobs_capture_indices=None,
        )
        broadcast = MagicMock(side_effect=lambda ids: ids.fill_(1))
        parallel = SimpleNamespace(
            attn_cp_size=2, attn_cp_group=SimpleNamespace(broadcast=broadcast)
        )
        with (
            patch.object(sampler_module, "is_npu", return_value=True),
            patch.object(sampler_module, "get_parallel", return_value=parallel),
            patch.object(sampler_module, "SYNC_TOKEN_IDS_ACROSS_TP", False),
        ):
            ids = sampler(output, info, True, [0], [None], torch.tensor([0]))
        broadcast.assert_called_once()
        self.assertEqual(ids.tolist(), [1])
        torch.testing.assert_close(
            output.next_token_logprobs, logits.log_softmax(-1)[:, 1]
        )

    @torch.random.fork_rng(devices=[])
    def test_min_p_filters_the_fused_top_k_top_p_output(self):
        """With min_p set, the fused npu_top_k_top_p path must drop the tokens
        below min_p * max probability, like the sorted fallback path."""
        logits = torch.tensor([[4.0, 3.0, 0.0, -float("inf")]])
        supports = {}
        for eligible in (True, False):
            with patch.object(
                sampler_module,
                "torch_npu",
                SimpleNamespace(npu_top_k_top_p=lambda *_: logits.clone()),
                create=True,
            ):
                token, weights = (
                    sampler_module.top_k_top_p_min_p_sampling_from_logits_ascend(
                        logits.clone(),
                        torch.tensor([3], dtype=torch.int32),
                        torch.ones(1),
                        torch.tensor([0.1]),
                        True,
                        None,
                        torch.zeros(1, dtype=torch.int64),
                        npu_top_k_top_p_eligible=eligible,
                        return_filtered_probs=True,
                    )
                )
            supports[eligible] = (weights[0] > 0).nonzero().flatten().tolist()
            self.assertIn(token.item(), supports[eligible])

        # softmax is about [0.72, 0.27, 0.01, 0]; min_p 0.1 cuts below 0.072.
        self.assertEqual(supports[True], [0, 1])
        self.assertEqual(supports[False], [0, 1])


@patch.object(sampler_module, "torch_npu", SimpleNamespace(), create=True)
class TestAscendSamplingMaskCapture(unittest.TestCase):
    def setUp(self):
        self.sampler = Sampler.__new__(Sampler)
        torch.nn.Module.__init__(self.sampler)
        self.sampler.use_ascend_backend = True

    @staticmethod
    def _sample(logits, *, fused=False, export=False, seed=None):
        return sampler_module.top_k_top_p_min_p_sampling_from_logits_ascend(
            logits.clone(),
            torch.tensor([2], dtype=torch.int32),
            torch.ones(1),
            torch.zeros(1),
            False,
            None if seed is None else torch.tensor([seed]),
            torch.zeros(1, dtype=torch.int64),
            npu_top_k_top_p_eligible=fused,
            return_filtered_probs=export,
        )

    @torch.random.fork_rng(devices=[])
    def test_cutoff_ties_and_overflow(self):
        # Emulate fused top-k=2 retaining both tokens tied at the cutoff.
        logits = torch.tensor([[3.0, 2.0, 2.0, -float("inf")]])
        self.sampler.tp_sync_group = self.sampler.cp_sync_group = None
        with patch.object(
            sampler_module,
            "torch_npu",
            SimpleNamespace(npu_top_k_top_p=lambda *_: logits.clone()),
        ):
            token, weights = self._sample(logits, fused=True, export=True)
        self.assertEqual((weights[0] > 0).nonzero().flatten().tolist(), [0, 1, 2])
        capture = self.sampler._build_ascend_sampling_mask_capture(
            weights, SimpleNamespace(sampling_mask_batch_indices=torch.tensor([0]))
        )
        for cap, mode in product((3, 2), ("support", "selected")):
            with self.subTest(cap=cap, mode=mode):
                self.sampler.sampling_mask_max_tokens = cap
                packed = self.sampler._build_sampling_mask_output(
                    token, capture, torch.tensor([0]) if mode == "support" else None
                )
                output = LogitsProcessorOutput(
                    next_token_logits=None, sampling_mask_output=packed
                )
                SchedulerBatchResultProcessor.materialize_sampling_mask_output(
                    [
                        SimpleNamespace(
                            return_sampling_mask=True, sampling_logprobs_mode=mode
                        )
                    ],
                    output,
                )
                status = (
                    SamplingMaskStatus.OK if cap == 3 else SamplingMaskStatus.OVERFLOW
                )
                self.assertEqual(output.next_token_sampling_mask_status, [status])
                if cap == 3:
                    self.assertEqual(
                        set(output.next_token_sampling_mask_idx[0]), {0, 1, 2}
                    )
                else:
                    self.assertEqual(output.next_token_sampling_mask_idx, [None])
                    self.assertEqual(output.next_token_sampling_logprobs, [None])

    def test_capture_only_requested_rows(self):
        weights = torch.arange(20, dtype=torch.float32).view(4, 5)
        for rows in ([0, 1, 2, 3], [1, 3]):
            with self.subTest(rows=rows):
                info = SimpleNamespace(sampling_mask_batch_indices=torch.tensor(rows))
                capture = self.sampler._build_ascend_sampling_mask_capture(
                    weights, info
                )
                self.assertEqual(capture.batch_rows.tolist(), rows)
                self.assertEqual(tuple(capture.weights.shape), (len(rows), 5))
                self.assertTrue(torch.equal(capture.weights, weights[rows]))
                self.assertIsNone(capture.token_ids)


if __name__ == "__main__":
    unittest.main()
