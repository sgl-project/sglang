"""Decode logits a beam-only batch gets in the LM head's dtype, without the fp32 copy."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

# The LM head has more rows than the vocabulary, as when its rows are padded.
ROWS, HIDDEN, VOCAB, LM_HEAD_ROWS = 3, 8, 37, 40


def _decode_logits(*, softcap, in_lm_head_dtype):
    """The logits of one LM head, and the graph buffer the forward was given."""
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn((ROWS, HIDDEN), generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    )
    lm_head = torch.nn.Linear(HIDDEN, LM_HEAD_ROWS, bias=False).requires_grad_(False)
    lm_head.weight.copy_(torch.randn((LM_HEAD_ROWS, HIDDEN), generator=generator))
    lm_head.to(device="cuda", dtype=torch.bfloat16)
    graph_buffer = torch.empty((ROWS, VOCAB), dtype=torch.float32, device="cuda")
    config = SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=softcap)
    with published_topology():
        output = LogitsProcessor(config)(
            torch.zeros(ROWS, dtype=torch.int64, device="cuda"),
            hidden_states,
            lm_head,
            LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
                next_token_logits_buffer=graph_buffer,
                beam_logits_in_lm_head_dtype=in_lm_head_dtype,
            ),
        )
    return output.next_token_logits, graph_buffer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestLogitsInLmHeadDtype(CustomTestCase):
    def test_same_values_as_the_fp32_copy(self):
        """The beams must not depend on whether the forward copied the logits to fp32."""
        fp32_copy, _ = _decode_logits(softcap=None, in_lm_head_dtype=False)
        logits, graph_buffer = _decode_logits(softcap=None, in_lm_head_dtype=True)
        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(logits.float(), fp32_copy))
        # Every graph size writes into the one buffer instead of keeping its own logits.
        self.assertEqual(
            logits.untyped_storage().data_ptr(),
            graph_buffer.untyped_storage().data_ptr(),
        )

    def test_softcapped_logits_stay_fp32(self):
        """Softcapping reads the LM head's output and writes fp32, so the two must
        not share storage."""
        fp32_copy, _ = _decode_logits(softcap=30.0, in_lm_head_dtype=False)
        logits, _ = _decode_logits(softcap=30.0, in_lm_head_dtype=True)
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.equal(logits, fp32_copy))


if __name__ == "__main__":
    unittest.main()
