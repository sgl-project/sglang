"""CPU-only tests for Ascend sampling dispatch and mask export contracts."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.layers import logits_processor
from sglang.srt.layers import sampler as sampler_module
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
    SamplingMaskStatus,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.sampling_test_utils import make_sampling_req, publish_sampling_context
from sglang.test.test_utils import CustomTestCase, published_topology

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestAscendLMHead(CustomTestCase):
    def test_scratch_matches_fp32_casts(self):
        """CUDA-compatible NPU tensors still need buffers for explicit FP32 casts."""
        hidden = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
        weight = torch.tensor([[1.0, 1 / 1024], [1.0, 1 / 512]], dtype=hidden.dtype)
        lm_head = SimpleNamespace(weight=weight)
        with published_topology():
            processor = LogitsProcessor(SimpleNamespace(vocab_size=weight.shape[0]))

        fp32_bytes = torch.empty((), dtype=torch.float32).element_size()
        for fp32_head, expected_scratch, expected_logits in (
            (
                True,
                (weight.numel() * fp32_bytes, hidden.shape[-1] * fp32_bytes),
                hidden.float() @ weight.float().T,
            ),
            (False, (0, 0), hidden @ weight.T),
        ):
            with (
                self.subTest(fp32_head=fp32_head),
                patch.object(logits_processor, "_is_npu", True),
                patch.object(logits_processor, "_is_cpu", False),
                patch.object(
                    torch.Tensor,
                    "is_cuda",
                    new_callable=PropertyMock,
                    return_value=True,
                ),
            ):
                processor.use_fp32_lm_head = fp32_head
                processor.use_fp32_lm_head_output = not fp32_head
                self.assertEqual(
                    processor.lm_head_scratch_bytes(hidden, lm_head), expected_scratch
                )
                torch.testing.assert_close(
                    processor._compute_lm_head(hidden, lm_head),
                    expected_logits,
                    rtol=0,
                    atol=0,
                )


class AscendPublicOperatorTest(unittest.TestCase):
    def setUp(self):
        sampler_ops = SimpleNamespace(
            top_k_top_p=lambda *args: sampler_module.torch_npu.npu_top_k_top_p(*args)
        )
        self.enterContext(
            patch.object(sampler_module, "npu_sampler_ops", sampler_ops, create=True)
        )
        self.enterContext(
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_op_supported",
                return_value=True,
            )
        )


class TestAscendSamplerDispatch(AscendPublicOperatorTest):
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
class TestAscendSamplingMaskCapture(AscendPublicOperatorTest):
    def setUp(self):
        super().setUp()
        publish_sampling_context(self, sampling_backend="ascend")
        self.enterContext(
            rc.get_parallel().override(tp_group=SimpleNamespace(device_group=None))
        )
        self.sampler = Sampler()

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
        with patch.object(
            sampler_module,
            "torch_npu",
            SimpleNamespace(npu_top_k_top_p=lambda *_: logits.clone()),
        ):
            token, weights = self._sample(logits, fused=True, export=True)
        self.assertEqual((weights[0] > 0).nonzero().flatten().tolist(), [0, 1, 2])
        capture = self.sampler._build_ascend_sampling_mask_capture(
            weights,
            SamplingBatchInfo(
                vocab_size=4,
                device="cpu",
                sampling_mask_batch_indices=torch.tensor([0]),
            ),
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
                req = make_sampling_req(
                    return_sampling_mask=True, sampling_logprobs_mode=mode
                )
                SchedulerBatchResultProcessor.materialize_sampling_mask_output(
                    [req], output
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
                info = SamplingBatchInfo(
                    vocab_size=5,
                    device="cpu",
                    sampling_mask_batch_indices=torch.tensor(rows),
                )
                capture = self.sampler._build_ascend_sampling_mask_capture(
                    weights, info
                )
                self.assertEqual(capture.batch_rows.tolist(), rows)
                self.assertEqual(tuple(capture.weights.shape), (len(rows), 5))
                self.assertTrue(torch.equal(capture.weights, weights[rows]))
                self.assertIsNone(capture.token_ids)


if __name__ == "__main__":
    unittest.main()
