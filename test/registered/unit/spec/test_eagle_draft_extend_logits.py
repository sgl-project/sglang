import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_draft_extend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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


class TestEagleDraftExtendPrefillProposal(CustomTestCase):
    def test_greedy_rows_propose_the_argmax_after_prefill(self):
        """Under rejection sampling a greedy row (top_k 1) proposes its argmax as
        the first draft token after a prefill; a sampled row keeps sampling."""
        rows, vocab = 4, 256
        torch.manual_seed(0)
        # Nearly flat, so a sampled draw rarely lands on the argmax.
        argmax = torch.tensor([3, 5, 7, 11])
        logits = torch.zeros(rows, vocab)
        logits[torch.arange(rows), argmax] = 0.01
        top_ks = torch.tensor([1, 1, 50, 1], dtype=torch.int32)
        batch = SimpleNamespace(
            seq_lens=torch.full((rows,), 16),
            sampling_info=SimpleNamespace(
                temperatures=torch.ones(rows, 1),
                top_ks=top_ks,
                sampling_seeds=None,
                facts=SamplingFacts.from_top_ks(
                    1, 50, need_top_p=False, need_min_p=False
                ),
            ),
        )
        draft_output = SimpleNamespace(next_token_logits=logits, hidden_states=None)
        draft_runner = SimpleNamespace(
            canary_manager=None,
            forward=lambda _: SimpleNamespace(logits_output=draft_output),
        )
        with (
            patch.object(
                eagle_draft_extend.ForwardBatch,
                "init_new",
                return_value=SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            ),
            patch.object(
                eagle_draft_extend,
                "get_spec",
                return_value=SimpleNamespace(speculative_use_rejection_sampling=True),
            ),
        ):
            draft = eagle_draft_extend._run_draft_extend_for_prefill(
                batch,
                draft_runner=draft_runner,
                target_hidden_states=torch.zeros(rows, 8),
                next_token_ids=torch.zeros(rows, dtype=torch.int64),
                speculative_algorithm=SpeculativeAlgorithm.EAGLE,
                topk=1,
                use_fused_draft_sample=False,
                mm_input_embeds=None,
            )

        greedy = top_ks <= 1
        torch.testing.assert_close(draft.topk_index[greedy, 0], argmax[greedy])
        self.assertNotEqual(draft.topk_index[2, 0].item(), argmax[2].item())
        torch.testing.assert_close(
            draft.topk_p, draft.draft_probs.gather(1, draft.topk_index)
        )


if __name__ == "__main__":
    unittest.main()
