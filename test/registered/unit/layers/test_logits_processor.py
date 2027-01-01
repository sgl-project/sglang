"""Unit tests for LogitsProcessor -- no server, no model weights."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch

from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROWS, HIDDEN, VOCAB = 3, 8, 37
SOFTCAP = 30.0
CUDA_ONLY_KERNELS = (
    "softcap_to_float32_logits",
    "cast_to_float32_logits",
    "fused_softcap",
)


def _npu_decode_logits(*, softcap, logits_buffer):
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn((ROWS, HIDDEN), generator=generator).to(torch.bfloat16)
    lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False).requires_grad_(False)
    lm_head.weight.copy_(4 * torch.randn((VOCAB, HIDDEN), generator=generator))
    lm_head.to(torch.bfloat16)
    config = SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=softcap)
    with published_topology(), ExitStack() as stack:
        processor = LogitsProcessor(config)
        # torch_npu's transfer_to_npu makes Tensor.is_cuda true for NPU tensors.
        stack.enter_context(
            patch.object(
                torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True
            )
        )
        stack.enter_context(patch.object(logits_processor, "_is_npu", True))
        for kernel in CUDA_ONLY_KERNELS:
            stack.enter_context(
                patch.object(
                    logits_processor,
                    kernel,
                    side_effect=AssertionError(f"{kernel} launched on NPU"),
                )
            )
        output = processor(
            torch.zeros(ROWS, dtype=torch.int64),
            hidden_states,
            lm_head,
            LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
                next_token_logits_buffer=logits_buffer,
            ),
        )
    return output.next_token_logits, (hidden_states @ lm_head.weight.T).float()


class TestLogitsProcessorOnNpu(CustomTestCase):
    def test_bf16_logits_finish_without_cuda_only_kernels(self):
        """NPU tensors report is_cuda; bf16 logits there must still be cast and
        softcapped to FP32 without launching the CUDA-only Triton kernels."""
        with self.subTest("softcap"):
            logits_buffer = torch.full((ROWS, VOCAB), float("nan"))
            logits, lm_head_logits = _npu_decode_logits(
                softcap=SOFTCAP, logits_buffer=logits_buffer
            )
            expected = SOFTCAP * torch.tanh(lm_head_logits / SOFTCAP)
            torch.testing.assert_close(logits, expected)
            torch.testing.assert_close(logits_buffer, expected)
        with self.subTest("graph logits buffer"):
            logits_buffer = torch.full((ROWS, VOCAB), float("nan"))
            logits, lm_head_logits = _npu_decode_logits(
                softcap=None, logits_buffer=logits_buffer
            )
            self.assertTrue(torch.equal(logits, lm_head_logits))
            self.assertTrue(torch.equal(logits_buffer, lm_head_logits))


if __name__ == "__main__":
    unittest.main()
