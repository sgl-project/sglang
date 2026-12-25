import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative import eagle_worker_common, eagle_worker_v2
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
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
    def test_only_the_stock_draft_top1_forwards_keep_vocab_shards(self):
        with published_topology():
            lm_head = VocabParallelEmbedding(64, 2, enable_tp=False)

        def keeps_shards(
            mode=ForwardMode.DECODE,
            target="Qwen3_5MoeForCausalLM",
            megakernel=None,
            rejection=False,
            hot_token_id=None,
            tp_group=None,
            draft_vocab=64,
        ):
            target_model = type(target, (torch.nn.Module,), {})()
            draft = torch.nn.Module()
            with published_topology():
                target_model.logits_processor = LogitsProcessor(
                    SimpleNamespace(vocab_size=64)
                )
                draft.logits_processor = processor = LogitsProcessor(
                    SimpleNamespace(vocab_size=draft_vocab)
                )
            # The topology fixture is single-rank. Model the TP-eligible LM head.
            processor._sharded_verify_eligible = True
            target_worker = SimpleNamespace(
                model_config=SimpleNamespace(vocab_size=64),
                model_runner=SimpleNamespace(model=target_model),
            )
            worker = SimpleNamespace(
                hot_token_id=hot_token_id,
                parallel_layout=SimpleNamespace(tp_group=tp_group),
                draft_runner=SimpleNamespace(
                    model=draft, model_config=processor.config
                ),
                target_worker=target_worker,
            )
            spec = SimpleNamespace(speculative_use_rejection_sampling=rejection)
            with patch.multiple(
                eagle_worker_v2,
                _is_cuda=True,
                get_spec=lambda: spec,
                built_megakernel=lambda model: megakernel,
            ):
                eagle_worker_common.bind_eagle_runtime_hooks(
                    target_worker,
                    supports_sharded_verify=True,
                    sharded_draft_model=EagleDraftWorker.sharded_top1_model(worker),
                )
            shards = processor._batch_vocab_shards(SimpleNamespace(forward_mode=mode))
            metadata = LogitsMetadata(forward_mode=mode, verify_vocab_shards=shards)
            return processor._verify_vocab_shard(lm_head, metadata) is not None

        self.assertTrue(keeps_shards())
        self.assertTrue(keeps_shards(mode=ForwardMode.DRAFT_EXTEND_V2))
        self.assertFalse(keeps_shards(mode=ForwardMode.EXTEND))
        self.assertFalse(keeps_shards(target="LlamaForCausalLM"))
        self.assertFalse(keeps_shards(megakernel=object()))
        self.assertFalse(keeps_shards(rejection=True))
        self.assertFalse(keeps_shards(hot_token_id=torch.arange(4)))
        self.assertFalse(keeps_shards(tp_group=object()))
        self.assertFalse(keeps_shards(draft_vocab=32))


if __name__ == "__main__":
    unittest.main()
