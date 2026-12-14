import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_cpu_ci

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


class TestEagerDraftExtendSelectIndex(unittest.TestCase):
    def _run_eager_draft_extend(
        self,
        *,
        gathered_buffer: bool,
        global_num_tokens_cpu=None,
    ):
        num_draft_tokens = 3
        bs = 2
        vocab_size = 5
        hidden_size = 4
        accept_lens = torch.tensor([2, 3], dtype=torch.int64)
        expected_select = torch.tensor([1, 5], dtype=torch.int64)
        full_logits = torch.arange(
            bs * num_draft_tokens * vocab_size, dtype=torch.float32
        ).reshape(bs * num_draft_tokens, vocab_size)
        full_hidden = torch.arange(
            bs * num_draft_tokens * hidden_size, dtype=torch.float32
        ).reshape(bs * num_draft_tokens, hidden_size)
        observed = {}

        def fake_prepare(draft_extend_input, batch, *_args, **_kwargs):
            return SimpleNamespace(
                forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                spec_info=draft_extend_input,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                global_num_tokens_cpu=global_num_tokens_cpu,
                input_ids=torch.zeros(bs * num_draft_tokens, dtype=torch.int64),
            )

        def fake_forward(forward_batch):
            sel = forward_batch.spec_info.select_index
            observed["select_index"] = sel
            observed["capture_hidden_mode"] = forward_batch.capture_hidden_mode
            logits = full_logits[sel] if sel is not None else full_logits
            hidden = (
                full_hidden[sel]
                if sel is not None
                and forward_batch.capture_hidden_mode == CaptureHiddenMode.LAST
                else full_hidden
            )
            return SimpleNamespace(
                logits_output=LogitsProcessorOutput(
                    next_token_logits=logits,
                    hidden_states=hidden,
                )
            )

        worker = EagleDraftWorker.__new__(EagleDraftWorker)
        worker.device = "cpu"
        worker.speculative_num_draft_tokens = num_draft_tokens
        worker.topk = 1
        worker.plan_stream = None
        worker.plan_stream_ctx = contextlib.nullcontext()
        worker.cuda_graph_runner_for_draft_extend = None
        worker.seed_dsa_topk_from_draft_extend = False
        worker.draft_runner = SimpleNamespace(
            canary_manager=None,
            forward=fake_forward,
        )
        worker.draft_runtime = SimpleNamespace(
            note_draft_extend=lambda: None,
            extend_tokens=lambda runner, batch, stock, active: stock(),
        )

        next_draft_input = SimpleNamespace(
            topk_p=None,
            topk_index=None,
            hidden_states=None,
            cuda_graph_compatible=True,
        )
        batch = SimpleNamespace(seq_lens=torch.tensor([10, 12], dtype=torch.int64))
        batch_result = SimpleNamespace(
            prepared_draft_extend_inputs=None,
            accept_lens=accept_lens,
            next_token_ids=torch.zeros(bs * num_draft_tokens, dtype=torch.int32),
            logits_output=SimpleNamespace(hidden_states=full_hidden),
            next_draft_input=next_draft_input,
        )
        fake_spec = SimpleNamespace(speculative_use_rejection_sampling=False)

        with (
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.prepare_for_draft_extend",
                side_effect=fake_prepare,
            ),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.require_gathered_buffer",
                return_value=gathered_buffer,
            ),
            mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.get_spec",
                return_value=fake_spec,
            ),
            mock.patch("sglang.srt.speculative.eagle_worker_v2.maybe_detect_nan"),
            mock.patch("sglang.srt.speculative.eagle_worker_v2.maybe_detect_inf"),
        ):
            worker._draft_extend_for_decode(batch, batch_result)

        return observed, next_draft_input, full_logits, full_hidden, expected_select

    def test_eager_draft_extend_prunes_lm_head_rows(self):
        observed, next_draft_input, full_logits, full_hidden, expected_select = (
            self._run_eager_draft_extend(gathered_buffer=False)
        )
        torch.testing.assert_close(observed["select_index"], expected_select)
        self.assertEqual(observed["capture_hidden_mode"], CaptureHiddenMode.LAST)
        torch.testing.assert_close(
            next_draft_input.hidden_states, full_hidden[expected_select]
        )
        expected_tokens = torch.argmax(
            full_logits[expected_select], dim=-1, keepdim=True
        )
        torch.testing.assert_close(next_draft_input.topk_index, expected_tokens)

    def test_eager_draft_extend_skips_pruning_with_dp_sync_or_gathered_buffer(self):
        for gathered_buffer, global_tokens in ((True, None), (False, [6, 6])):
            with self.subTest(
                gathered_buffer=gathered_buffer, global_tokens=global_tokens
            ):
                (
                    observed,
                    next_draft_input,
                    full_logits,
                    full_hidden,
                    expected_select,
                ) = self._run_eager_draft_extend(
                    gathered_buffer=gathered_buffer,
                    global_num_tokens_cpu=global_tokens,
                )
                self.assertIsNone(observed["select_index"])
                self.assertEqual(
                    observed["capture_hidden_mode"], CaptureHiddenMode.FULL
                )
                torch.testing.assert_close(
                    next_draft_input.hidden_states, full_hidden[expected_select]
                )
                expected_tokens = torch.argmax(
                    full_logits[expected_select], dim=-1, keepdim=True
                )
                torch.testing.assert_close(next_draft_input.topk_index, expected_tokens)


if __name__ == "__main__":
    unittest.main()
