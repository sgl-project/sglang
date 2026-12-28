"""A covered megakernel decode step may reduce the LM head's vocabulary shard itself
in place of LogitsProcessor's vocabulary gather."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

LOCAL_ROWS = 2  # this DP rank's rows among the 4 rows every DP rank gathers


class _DpShardHead(LogitsProcessor):
    """The vocabulary-parallel LM head under DP attention, with its collectives
    stood in: the shard logits of the gathered rows are twice the hidden states,
    this DP rank's rows come first, and the vocabulary gather doubles the width."""

    def __init__(self):
        super().__init__(SimpleNamespace(vocab_size=8))
        self.do_tensor_parallel_all_gather_dp_attn = True
        self.use_attn_tp_group = False
        self.lm_head_runs = 0

    def _lm_head_shard_logits(self, hidden_states, lm_head, logits_metadata, **kw):
        self.lm_head_runs += 1
        return hidden_states * 2, hidden_states[:LOCAL_ROWS]

    def _gather_vocab_logits(self, logits, local_hidden_states, *args, **kw):
        return torch.cat([logits, logits], dim=-1)[: local_hidden_states.shape[0]]

    def _scatter_dp_attn_logits(self, logits, local_hidden_states, logits_metadata):
        return logits[: local_hidden_states.shape[0]]


class TestLmHeadVocabReduce(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.hidden = torch.arange(16.0).view(4, 4)

    def _forward(self, reduce, mode=ForwardMode.DECODE):
        processor = _DpShardHead()
        with get_forward().scoped(
            megakernel_slots=MegakernelSlots(lm_head_vocab_reduce=reduce)
        ):
            out = processor.forward(
                torch.zeros(4, dtype=torch.long),
                self.hidden,
                None,
                LogitsMetadata(forward_mode=mode),
            )
        return processor, out

    def test_the_slot_reduces_the_shard_logits_in_place_of_the_gather(self):
        shard = object()
        seen = {}

        def reduce(logits, *, scatter, sample_indices):
            seen.update(logits=logits, sample_indices=sample_indices)
            seen["local"] = scatter(torch.arange(4).view(-1, 1))
            return shard

        processor, out = self._forward(reduce)
        self.assertTrue(torch.equal(seen["logits"], self.hidden * 2))
        self.assertEqual(seen["local"].view(-1).tolist(), [0, 1])
        self.assertIsNone(seen["sample_indices"])
        self.assertIs(out.next_token_logits, seen["logits"])
        self.assertEqual(out.next_token_logits_layout.kind, "vocab")
        self.assertIs(out.next_token_logits_layout.vocab, shard)
        self.assertEqual(processor.lm_head_runs, 1)

    def test_a_declining_slot_gathers_the_same_logits(self):
        decline = MagicMock(return_value=None)
        processor, out = self._forward(decline)
        decline.assert_called_once()
        self.assertEqual(out.next_token_logits.shape, (LOCAL_ROWS, 8))
        self.assertIsNone(out.next_token_logits_layout)
        self.assertEqual(processor.lm_head_runs, 1)

    def test_target_verify_keeps_the_full_vocabulary(self):
        reduce = MagicMock(return_value=object())
        _, out = self._forward(reduce, mode=ForwardMode.TARGET_VERIFY)
        reduce.assert_not_called()
        self.assertEqual(out.next_token_logits.shape, (LOCAL_ROWS, 8))


if __name__ == "__main__":
    unittest.main()
