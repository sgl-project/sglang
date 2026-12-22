"""Decode logits returned in the LM head's dtype, without the fp32 copy."""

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


def _decode_logits(*, in_lm_head_dtype):
    """The logits of one LM head, and the graph buffer the forward was given."""
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn((ROWS, HIDDEN), generator=generator).to(
        device="cuda", dtype=torch.bfloat16
    )
    lm_head = torch.nn.Linear(HIDDEN, LM_HEAD_ROWS, bias=False).requires_grad_(False)
    lm_head.weight.copy_(torch.randn((LM_HEAD_ROWS, HIDDEN), generator=generator))
    lm_head.to(device="cuda", dtype=torch.bfloat16)
    graph_buffer = torch.empty((ROWS, VOCAB), dtype=torch.float32, device="cuda")
    config = SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None)
    with published_topology():
        output = LogitsProcessor(config)(
            torch.zeros(ROWS, dtype=torch.int64, device="cuda"),
            hidden_states,
            lm_head,
            LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
                next_token_logits_buffer=graph_buffer,
                logits_in_lm_head_dtype=in_lm_head_dtype,
            ),
        )
    return output.next_token_logits, graph_buffer


class TestDeferredGatherDtype(CustomTestCase):
    def test_keep_dtype_is_opt_in_and_removes_padding(self):
        shard = torch.arange(ROWS * 20, dtype=torch.bfloat16).view(ROWS, 20)
        gathered = torch.cat([shard, -shard], dim=1)
        config = SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None)
        with published_topology():
            processor = LogitsProcessor(config)
        processor._logits_gatherer = lambda x: torch.cat([x, -x], dim=1)
        original = LogitsProcessor.finish_deferred_gather(processor, shard)
        compact = LogitsProcessor.finish_deferred_gather(
            processor, shard, keep_dtype=True
        )
        self.assertEqual(original.dtype, torch.float32)
        self.assertEqual(compact.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(compact, gathered[:, :VOCAB]))
        self.assertTrue(torch.equal(original, compact.float()))

    def test_softcap_keeps_its_existing_gather(self):
        logits = torch.zeros(ROWS, 20, dtype=torch.bfloat16)
        expected = torch.ones(ROWS, VOCAB, dtype=torch.float32)

        def softcap(x, bias, *, use_buffer):
            self.assertIs(x, logits)
            self.assertIsNone(bias)
            self.assertFalse(use_buffer)
            return expected

        processor = SimpleNamespace(
            final_logit_softcapping=2.0, _gather_softcap_fused=softcap
        )
        for keep_dtype in (False, True):
            output = LogitsProcessor.finish_deferred_gather(
                processor, logits, keep_dtype=keep_dtype
            )
            self.assertIs(output, expected)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestLogitsInLmHeadDtype(CustomTestCase):
    def test_same_values_as_the_fp32_copy(self):
        """The reader must not depend on whether the forward copied the logits to fp32."""
        fp32_copy, _ = _decode_logits(in_lm_head_dtype=False)
        logits, graph_buffer = _decode_logits(in_lm_head_dtype=True)
        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(logits.float(), fp32_copy))
        # Every graph size writes into the one buffer instead of keeping its own logits.
        self.assertEqual(
            logits.untyped_storage().data_ptr(),
            graph_buffer.untyped_storage().data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
