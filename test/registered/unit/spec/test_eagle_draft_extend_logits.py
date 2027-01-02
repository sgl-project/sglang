import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative import eagle_megakernel, eagle_worker_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestEagleDraftExtendLogitsPruning(unittest.TestCase):
    def setUp(self):
        self.hidden_states = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        self.select_index = torch.tensor([2, 4], dtype=torch.int64)

    def _metadata(self, capture_hidden_mode=CaptureHiddenMode.LAST):
        return LogitsMetadata(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            capture_hidden_mode=capture_hidden_mode,
            draft_extend_select_index=self.select_index,
        )

    def _stored_hidden_states(
        self,
        *,
        hidden_states_before_norm=None,
        aux_hidden_states=None,
        capture_hidden_mode=CaptureHiddenMode.LAST,
    ):
        metadata = self._metadata(capture_hidden_mode)
        (
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            _,
            _,
        ) = LogitsProcessor._get_pruned_states(
            None,
            self.hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            metadata,
        )
        return LogitsProcessor._get_hidden_states_to_store(
            None,
            self.hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            pruned_states,
            pruned_states_before_norm,
            aux_pruned_states,
            sample_indices,
            metadata,
        )

    def test_last_hidden_states_use_selected_rows(self):
        actual = self._stored_hidden_states()
        torch.testing.assert_close(actual, self.hidden_states[self.select_index])

    def test_last_pre_norm_hidden_states_use_selected_rows(self):
        hidden_states_before_norm = self.hidden_states + 100
        actual = self._stored_hidden_states(
            hidden_states_before_norm=hidden_states_before_norm
        )
        torch.testing.assert_close(actual, hidden_states_before_norm[self.select_index])

    def test_last_aux_hidden_states_use_selected_rows(self):
        aux_hidden_states = [self.hidden_states + 100, self.hidden_states + 200]
        actual = self._stored_hidden_states(aux_hidden_states=aux_hidden_states)
        expected = pack_aux_hidden_states(
            [hidden[self.select_index] for hidden in aux_hidden_states]
        )
        torch.testing.assert_close(actual, expected)

    def test_last_packed_aux_hidden_states_use_selected_rows(self):
        aux_hidden_states = torch.cat(
            [self.hidden_states + 100, self.hidden_states + 200], dim=-1
        )
        actual = self._stored_hidden_states(aux_hidden_states=aux_hidden_states)
        torch.testing.assert_close(actual, aux_hidden_states[self.select_index])

    def test_full_hidden_capture_stays_unpruned(self):
        aux_hidden_states = [self.hidden_states + 100, self.hidden_states + 200]
        actual = self._stored_hidden_states(
            aux_hidden_states=aux_hidden_states,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        torch.testing.assert_close(actual, pack_aux_hidden_states(aux_hidden_states))


class TestShardedDraftGate(CustomTestCase):
    def test_draft_shares_the_target_key_exchange(self):
        """Only matching TP groups and vocabularies can reuse the target's keys."""
        with published_topology():
            target = torch.nn.Module()
            target.logits_processor = LogitsProcessor(SimpleNamespace(vocab_size=64))
            draft = torch.nn.Module()
            draft.logits_processor = LogitsProcessor(SimpleNamespace(vocab_size=64))
        target.logits_processor.sharded_verify = True
        draft.logits_processor._sharded_verify_eligible = True
        worker = SimpleNamespace(
            topk=1,
            hot_token_id=None,
            draft_probs_vocab_size=64,
            target_vocab_size=64,
            draft_runtime=eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME,
            draft_parallel_layout=SimpleNamespace(tp_group=None),
            target_worker=SimpleNamespace(model_runner=SimpleNamespace(model=target)),
            draft_runner=SimpleNamespace(model=draft),
        )
        enable = eagle_worker_v2.EAGLEWorkerV2._enable_vocab_shard_draft
        with (
            published_topology(tp_size=2),
            patch.object(eagle_worker_v2, "_is_cuda", True),
        ):
            target.lm_head = VocabParallelEmbedding(64, 2, padding_size=64)
            # A draft can have a separate output head despite the same model vocabulary.
            draft.lm_head = VocabParallelEmbedding(32, 2, padding_size=32)
            self.assertFalse(enable(worker))
            draft.lm_head = target.lm_head
            with patch.object(worker, "draft_probs_vocab_size", 32):
                self.assertFalse(enable(worker))
            with patch.object(worker.draft_parallel_layout, "tp_group", object()):
                self.assertFalse(enable(worker))
            with patch.object(target.logits_processor, "sharded_verify", False):
                self.assertFalse(enable(worker))
            self.assertTrue(enable(worker))
            layout = draft.logits_processor._draft_vocab_layout
            self.assertIsNone(layout.local_rows)
            self.assertEqual(layout.vocab.valid, 32)


if __name__ == "__main__":
    unittest.main()
