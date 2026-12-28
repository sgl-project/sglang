"""A covered megakernel decode step may reduce the LM head's vocabulary shard itself
in place of LogitsProcessor's vocabulary gather."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_forward
from sglang.srt.speculative import eagle_worker_v2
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


class TestDraftLoopWithAShardLayout(CustomTestCase):
    """The EAGLE draft loop on a draft forward that kept its logits on the vocabulary
    shards: a megakernel's fold supplies the tokens the slot took; without a fold the
    loop exchanges the shards' top-1 itself."""

    STEPS = 3

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _draft(self, *, fold, local_rows):
        # The shard logits hold both DP ranks' rows; their argmax is column 3.
        logits = torch.zeros(2 * LOCAL_ROWS, 8)
        logits[:, 3] = 1.0
        output = LogitsProcessorOutput(
            next_token_logits=logits,
            next_token_logits_layout=LogitsLayout(
                kind="vocab",
                group="tp",
                vocab=VocabSlice(start=0, valid=8, vocab_size=16),
                local_rows=local_rows,
            ),
            hidden_states=torch.zeros(LOCAL_ROWS, 4),
        )
        worker = SimpleNamespace(
            hot_token_id=None,
            topk=1,
            speculative_num_steps=self.STEPS,
            speculative_num_draft_tokens=self.STEPS + 1,
            index_share_for_mtp_iteration=False,
            seed_dsa_topk_from_draft_extend=False,
            _topk1_parents_prealloc=torch.zeros(LOCAL_ROWS, self.STEPS + 1),
            _topk1_score_indices_prealloc=torch.zeros(LOCAL_ROWS, self.STEPS),
            _build_verify_draft_probs=lambda probs, tokens: None,
            draft_attn_backend=SimpleNamespace(attn_backends=[None] * self.STEPS),
            draft_runner=SimpleNamespace(
                canary_manager=None,
                model_config=SimpleNamespace(model_is_mrope=False),
                forward=lambda batch: SimpleNamespace(logits_output=output),
            ),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=LOCAL_ROWS,
            out_cache_loc=torch.arange(LOCAL_ROWS * self.STEPS),
            positions=torch.arange(LOCAL_ROWS),
            mm_input_embeds=None,
            return_logprob=False,
            draft_step_fold=fold,
            spec_info=SimpleNamespace(
                topk_p=torch.ones(LOCAL_ROWS, 1),
                topk_index=torch.full((LOCAL_ROWS, 1), 5),
                hidden_states=torch.zeros(LOCAL_ROWS, 4),
            ),
        )

        def shard_argmax(logits, layout):
            """distributed_argmax over one shard: every rank's rows without local_rows."""
            return logits.argmax(-1, keepdim=True)[: layout.local_rows]

        with (
            patch.object(eagle_worker_v2, "_is_cuda", True),
            patch.object(
                eagle_worker_v2, "forward_context", lambda *a, **k: nullcontext()
            ),
            patch.object(eagle_worker_v2, "distributed_argmax", shard_argmax),
        ):
            _, _, tokens, _ = eagle_worker_v2.EagleDraftWorker.draft_forward(
                worker, batch, greedy=True
            )
        return tokens.tolist(), batch.positions.tolist()

    def test_a_fold_supplies_the_tokens_its_slot_took(self):
        class Fold:
            def finalize(self, logits, positions, draft_tokens, column, mrope):
                tokens = torch.full((LOCAL_ROWS, 1), 10 + column)
                draft_tokens[:, column : column + 1].copy_(tokens)
                positions.add_(1)
                return torch.ones(LOCAL_ROWS, 1), tokens

        tokens, positions = self._draft(fold=Fold(), local_rows=None)
        self.assertEqual(tokens, [[5, 11, 12]] * LOCAL_ROWS)
        self.assertEqual(positions, [2, 3])

    def test_without_a_fold_the_loop_exchanges_the_shards_top1(self):
        tokens, positions = self._draft(fold=None, local_rows=LOCAL_ROWS)
        self.assertEqual(tokens, [[5, 3, 3]] * LOCAL_ROWS)
        self.assertEqual(positions, [2, 3])


if __name__ == "__main__":
    unittest.main()
