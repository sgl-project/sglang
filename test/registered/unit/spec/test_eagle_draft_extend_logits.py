import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.multi_layer_eagle import (
    fill_draft_extend_prepare_buffers_native,
)
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative import (
    multi_layer_eagle_draft_extend_cuda_graph_runner as multi_eagle_cgr,
)
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    _eager_draft_extend_prune_logits,
)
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


class TestMultiLayerEagleDraftExtendPruning(unittest.TestCase):
    def _make_runner(self, *, prune: bool, mlp_tp_gather: bool, attn_tp_gather: bool):
        max_bs, width, vocab, hidden, num_dp_ranks = 4, 4, 16, 8, 2
        max_num_token = max_bs * width
        gathered = mlp_tp_gather or attn_tp_gather
        num_global = (num_dp_ranks if mlp_tp_gather else 1) if gathered else 0
        runner = multi_eagle_cgr.MultiLayerEagleDraftExtendCudaGraphRunner.__new__(
            multi_eagle_cgr.MultiLayerEagleDraftExtendCudaGraphRunner
        )
        runner.buffers = multi_eagle_cgr.MultiLayerEagleDraftExtendInputBuffers(
            input_ids=torch.zeros((max_num_token,), dtype=torch.int64),
            out_cache_loc=torch.ones((max_num_token,), dtype=torch.int64),
            positions=torch.zeros((max_num_token,), dtype=torch.int64),
            seq_lens=torch.ones((max_bs,), dtype=torch.int32),
            seq_lens_cpu=torch.ones((max_bs,), dtype=torch.int32),
            req_pool_indices=torch.zeros((max_bs,), dtype=torch.int64),
            mamba_track_indices=None,
            num_correct_drafts=torch.ones((max_bs,), dtype=torch.int32),
            num_accept_tokens=torch.ones((max_bs,), dtype=torch.int32),
            extend_seq_lens=torch.full((max_bs,), width, dtype=torch.int32),
            extend_start_loc=torch.arange(
                0, max_num_token, step=width, dtype=torch.int32
            ),
            select_index=torch.arange(max_bs, dtype=torch.int64) * width + width - 1,
            mrope_positions=torch.zeros((3, max_num_token), dtype=torch.int64),
            hidden_states=torch.zeros((max_num_token, hidden), dtype=torch.float32),
            next_token_logits_buffer=torch.zeros(
                (max_bs if prune else max_num_token, vocab), dtype=torch.float32
            ),
            global_num_tokens_gpu=(
                torch.zeros((num_global,), dtype=torch.int32) if num_global else None
            ),
            global_num_tokens_for_logprob_gpu=(
                torch.zeros((num_global,), dtype=torch.int32) if num_global else None
            ),
            temperatures=None,
            draft_probs=None,
            sampling_seed=None,
            top_ks=None,
        )
        runner.captured_req_width = width
        runner.num_front_tokens = 0
        runner.extend_seq_lens_cpu = [width] * max_bs
        runner.forward_mode = ForwardMode.DRAFT_EXTEND_V2
        runner.prune_draft_extend_logits = prune
        runner.require_mlp_tp_gather = mlp_tp_gather
        runner.require_attn_tp_gather = attn_tp_gather
        runner.num_dp_ranks = num_dp_ranks
        runner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_standalone=lambda: False),
            runner_ids=SimpleNamespace(bind_runner_slots=lambda _batch: None),
        )
        return runner

    def test_gathered_and_plain_counts_track_pruning(self):
        for mlp_gather, attn_gather in ((True, True), (False, True), (False, False)):
            for prune in (True, False):
                with self.subTest(
                    mlp_gather=mlp_gather, attn_gather=attn_gather, prune=prune
                ):
                    runner = self._make_runner(
                        prune=prune,
                        mlp_tp_gather=mlp_gather,
                        attn_tp_gather=attn_gather,
                    )
                    batch = runner.get_forward_batch(4)
                    expected_rows = 4 if prune else 16
                    self.assertEqual(
                        batch.next_token_logits_buffer.shape[0], expected_rows
                    )
                    self.assertEqual(batch.spec_info.select_index is not None, prune)
                    if mlp_gather or attn_gather:
                        ranks = 2 if mlp_gather else 1
                        self.assertEqual(batch.global_num_tokens_cpu, [16] * ranks)
                        self.assertEqual(
                            batch.global_num_tokens_for_logprob_cpu,
                            [expected_rows] * ranks,
                        )
                        self.assertEqual(
                            batch.global_num_tokens_for_logprob_gpu.tolist(),
                            [expected_rows] * ranks,
                        )
                    else:
                        self.assertIsNone(batch.global_num_tokens_for_logprob_cpu)

    def test_native_prepare_buffers_and_eager_fallback_pruning(self):
        max_bs, bs, raw_bs, width = 4, 2, 1, 3
        max_tok = max_bs * width
        for prune, expected_lp in ((True, bs), (False, bs * width)):
            with self.subTest(prune=prune):
                seq_lens = torch.full((max_bs,), 99, dtype=torch.int32)
                g_tok = torch.zeros((2,), dtype=torch.int32)
                g_lp = torch.zeros((2,), dtype=torch.int32)
                fill_draft_extend_prepare_buffers_native(
                    torch.zeros((max_tok,), dtype=torch.int64),
                    torch.zeros((max_tok,), dtype=torch.int64),
                    torch.zeros((max_tok,), dtype=torch.int64),
                    seq_lens,
                    torch.zeros((max_bs,), dtype=torch.int64),
                    torch.zeros((max_bs,), dtype=torch.int32),
                    torch.zeros((max_bs,), dtype=torch.int32),
                    torch.zeros((max_bs,), dtype=torch.int32),
                    g_tok,
                    g_lp,
                    None,
                    torch.arange(width, dtype=torch.int64),
                    torch.arange(width, dtype=torch.int64),
                    torch.arange(width, dtype=torch.int64),
                    torch.tensor([5], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int64),
                    torch.tensor([2], dtype=torch.int32),
                    None,
                    raw_bs,
                    bs,
                    width,
                    0,
                    1,
                    prune_logits=prune,
                )
                self.assertEqual(seq_lens.tolist(), [5, 1, 1, 1])
                self.assertEqual(g_tok.tolist(), [bs * width, bs * width])
                self.assertEqual(g_lp.tolist(), [expected_lp, expected_lp])

        self.assertTrue(_eager_draft_extend_prune_logits(None))
        self.assertFalse(
            _eager_draft_extend_prune_logits(
                SimpleNamespace(prune_draft_extend_logits=False)
            )
        )


if __name__ == "__main__":
    unittest.main()
