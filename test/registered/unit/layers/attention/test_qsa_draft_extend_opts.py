"""Unit tests for QSA draft-extend selected-rows, KV-only prefill, and no-sync PLE reset."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.qwen_sparse_attn_backend import (  # noqa: E402
    QwenSparseAttnBackend,
)
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP  # noqa: E402
from sglang.srt.speculative import eagle_worker_v2 as eagle_mod  # noqa: E402
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput  # noqa: E402


class TestQSADraftExtendOpts(CustomTestCase):
    def test_selected_draft_extend_rows_gating(self):
        select_idx = torch.tensor([1, 4], dtype=torch.int64)
        spec_info = EagleDraftExtendInput(select_index=select_idx)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_info,
            attn_cp_metadata=None,
        )

        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        self.assertIs(backend.selected_draft_extend_rows(batch), select_idx)

        extend_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            spec_info=spec_info,
            attn_cp_metadata=None,
        )
        self.assertIsNone(backend.selected_draft_extend_rows(extend_batch))

        idle_batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            spec_info=spec_info,
            attn_cp_metadata=None,
        )
        self.assertIsNone(backend.selected_draft_extend_rows(idle_batch))

    def test_forward_extend_selected_rows_and_kv_cached_paths(self):
        stored = []
        paged_calls = []
        select_idx = torch.tensor([1, 3], dtype=torch.int64)

        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        backend._fused_kv_pool_eligible = False
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                layer=lambda _lid: SimpleNamespace(
                    store=lambda layer, loc, k, v: stored.append((loc, k, v))
                )
            )
        )

        def fake_paged(q, layer, forward_batch, topk_indices, rows=None):
            paged_calls.append((q.shape[0], rows))
            return torch.full((q.shape[0], 4), 7.0)

        backend._forward_paged_attention = fake_paged
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=2, head_dim=2, v_head_dim=2)

        # Case 1: kv_cached_rows == 0 -> stores KV, scatters selected rows.
        spec_uncached = EagleDraftExtendInput(select_index=select_idx, kv_cached_rows=0)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_uncached,
            attn_cp_metadata=None,
            out_cache_loc=torch.arange(5),
        )
        q = torch.zeros(5, 4)
        out = backend.forward_extend(
            q, q.clone(), q.clone(), layer, batch, topk_indices=torch.zeros(2, 4)
        )
        self.assertEqual(len(stored), 1)
        self.assertEqual(paged_calls[-1][0], 2)
        self.assertIs(paged_calls[-1][1], select_idx)
        torch.testing.assert_close(out[select_idx], torch.full((2, 4), 7.0))
        torch.testing.assert_close(out[[0, 2, 4]], torch.zeros(3, 4))

        # Case 2: kv_cached_rows > 0 -> skips KV store and returns selected rows directly.
        spec_cached = EagleDraftExtendInput(select_index=select_idx, kv_cached_rows=5)
        batch_cached = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_cached,
            attn_cp_metadata=None,
            out_cache_loc=torch.arange(5),
        )
        out_cached = backend.forward_extend(
            torch.zeros(2, 4),
            torch.zeros(2, 4),
            torch.zeros(2, 4),
            layer,
            batch_cached,
            topk_indices=torch.zeros(2, 4),
        )
        self.assertEqual(len(stored), 1)
        self.assertEqual(out_cached.shape, (2, 4))

    def test_can_split_prefill_draft_extend_for_qwen4_mtp(self):
        mtp = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
        worker = eagle_mod.EagleDraftWorker.__new__(eagle_mod.EagleDraftWorker)
        # The DSA FP8 prefill exclusion must not reach a QSA draft.
        worker.draft_runner = SimpleNamespace(
            model=mtp, kv_cache_dtype=torch.float8_e4m3fn
        )

        parallel = SimpleNamespace(
            attn_dp_enabled=False, enable_prefill_cp=False, dcp_enabled=False
        )
        exec_cfg = SimpleNamespace(
            features=SimpleNamespace(enable_return_indexer_topk=False),
            kernel=SimpleNamespace(dsa_prefill_backend="flashmla_auto"),
        )
        with (
            patch.object(eagle_mod, "_is_cuda", True),
            patch.object(eagle_mod, "get_parallel", return_value=parallel),
            patch.object(eagle_mod, "get_exec", return_value=exec_cfg),
        ):
            mtp.config = SimpleNamespace(
                indexer_n_heads=4,
                indexer_kv_heads=1,
                indexer_head_dim=64,
                indexer_budget=2048,
                indexer_compress_ratio=4,
            )
            self.assertTrue(worker._can_split_prefill_draft_extend())
            # A non-QSA draft extends through a backend without a KV-only write.
            mtp.config = SimpleNamespace()
            self.assertFalse(worker._can_split_prefill_draft_extend())

    def test_prefill_split_runs_group_aligned_tails_on_the_next_embeddings(self):
        # Prompts of 9 and 7 tokens at QSA ratio 4: tails of 1 and 3 rows.
        extend_lens, seq_lens = [9, 7], torch.tensor([9, 7])
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.arange(100, 116),
            out_cache_loc=torch.arange(16),
            prefix_lens=[0, 0],
            extend_lens=extend_lens,
            extend_num_tokens=16,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.clone(),
            seq_lens_sum=16,
            return_logprob=False,
            extend_input_logprob_token_ids=None,
            global_num_tokens=None,
            draft_global_num_tokens=None,
            chunked_req_next_prompt_token=None,
        )
        kv_forwards, tail_calls, split_tails = [], [], []
        worker = eagle_mod.EagleDraftWorker.__new__(eagle_mod.EagleDraftWorker)
        worker.can_split_prefill_draft_extend = True
        worker.qsa_compress_ratio = 4
        worker.draft_runtime = SimpleNamespace(note_draft_extend=lambda: None)
        worker.draft_runner = SimpleNamespace(
            prefill_cuda_graph_runner=None, forward=kv_forwards.append
        )
        worker.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(prefill_cuda_graph_runner=None)
        )
        worker._draft_canary_ctx = lambda forward_batch: nullcontext()
        worker._run_draft_extend_for_prefill = lambda b, **kw: tail_calls.append(
            (b, kw)
        )
        mm_embeds = torch.arange(16, dtype=torch.float32)[:, None]
        with (
            patch.object(
                eagle_mod,
                "should_split_prefill_draft_extend",
                lambda b, **kw: split_tails.append(kw["tail_lens"]) or True,
            ),
            patch.object(
                eagle_mod.ForwardBatch,
                "init_new",
                lambda b, runner, **kw: SimpleNamespace(batch=b, mm_input_embeds=None),
            ),
        ):
            worker._draft_extend_for_prefill(
                batch,
                target_hidden_states=torch.zeros(16, 2),
                next_token_ids=torch.tensor([7, 8]),
                mm_input_embeds=mm_embeds,
            )
        self.assertEqual(split_tails, [[1, 3]])
        self.assertEqual(kv_forwards[0].batch.extend_lens, [8, 4])
        torch.testing.assert_close(
            kv_forwards[0].mm_input_embeds.flatten(),
            torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13.0]),
        )
        tail_batch, tail_kwargs = tail_calls[0]
        self.assertEqual(tail_batch.prefix_lens, [8, 4])
        self.assertEqual(tail_batch.input_ids.tolist(), [7, 114, 115, 8])
        # Each tail row takes the next prompt row's embedding; a request's last row
        # is embedded from its tail token by the draft model.
        torch.testing.assert_close(
            tail_kwargs["mm_input_embeds"].flatten(), torch.tensor([8, 14, 15, 15.0])
        )

    def test_forward_kv_only_preserves_multimodal_prefix_embeddings(self):
        mtp = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
        seen = []
        mtp._npu_quant_context = lambda: nullcontext()
        mtp._mtp_input_fusion = lambda emb, hid: emb + hid
        mtp.model = SimpleNamespace(
            embed_tokens=lambda ids: torch.full((ids.numel(), 4), -99.0),
            forward_kv_only=lambda positions, forward_batch, hidden_states: seen.append(
                hidden_states.clone()
            ),
        )
        mm_embeds = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        spec_info = EagleDraftExtendInput(hidden_states=torch.ones(3, 4), kv_only=True)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mm_input_embeds=mm_embeds.clone(),
            contains_mm_inputs=lambda: True,
            extend_start_loc=torch.tensor([0]),
            extend_seq_lens=torch.tensor([3]),
            spec_info=spec_info,
        )
        out = mtp.forward_kv_only(
            torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]), batch
        )
        self.assertIsNone(out.next_token_logits)
        torch.testing.assert_close(seen[0], mm_embeds + 1.0)

    def test_forward_selected_rows_slices_2d_mrope_positions(self):
        mtp = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
        seen_positions = []
        mtp._npu_quant_context = lambda: nullcontext()
        mtp._prepare_input_embeds = lambda ids, fb, emb: torch.ones(ids.numel(), 4)
        mtp._mtp_input_fusion = lambda emb, hid: emb + hid
        mtp.hc_count = 1
        mtp.hidden_size = 4
        mtp.lm_head = None
        mtp.logits_processor = lambda ids, hid, head, meta: SimpleNamespace(
            next_token_logits=hid
        )

        class FakeModel:
            def forward_kv_only(self, positions, forward_batch, hidden_states):
                pass

            def __call__(self, ids, positions, forward_batch, hidden_states):
                seen_positions.append(positions.clone())
                return hidden_states

        mtp.model = FakeModel()
        select_idx = torch.tensor([1, 3], dtype=torch.int64)
        positions_2d = torch.arange(15, dtype=torch.int64).reshape(3, 5)
        spec_info = EagleDraftExtendInput(
            hidden_states=torch.zeros(5, 4), select_index=select_idx
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_info,
        )
        with (
            patch(
                "sglang.srt.models.qwen4_exp_mtp.LogitsMetadata.from_forward_batch",
                return_value=SimpleNamespace(draft_extend_select_index=select_idx),
            ),
            patch(
                "sglang.srt.models.qwen4_exp_mtp.get_global_expert_distribution_recorder",
                return_value=SimpleNamespace(disable_this_region=lambda: nullcontext()),
            ),
        ):
            mtp._forward_selected_rows(torch.arange(5), positions_2d, batch, select_idx)
        self.assertEqual(seen_positions[0].shape, (3, 2))
        torch.testing.assert_close(seen_positions[0], positions_2d[:, select_idx])

    def test_ple_reset_slots_index_fill_matches_slice_assignment(self):
        conv_a = ShortConvPool(
            size=4, state_shape=(2, 3), layer_ids=[0], dtype=torch.float32, device="cpu"
        )
        conv_b = ShortConvPool(
            size=4, state_shape=(2, 3), layer_ids=[0], dtype=torch.float32, device="cpu"
        )
        conv_a.conv_state.fill_(3.0)
        conv_b.conv_state.fill_(3.0)
        idx = torch.tensor([1, 3], dtype=torch.int32)
        conv_a.conv_state[:, idx] = 0
        conv_b.reset_slots(idx)
        torch.testing.assert_close(conv_a.conv_state, conv_b.conv_state)

        ngram_a = NGramPool(size=4, context_len=3, eos_token_id=17, device="cpu")
        ngram_b = NGramPool(size=4, context_len=3, eos_token_id=17, device="cpu")
        ngram_a.context.fill_(5)
        ngram_b.context.fill_(5)
        ngram_a.context[idx.to(dtype=torch.long)] = 17
        ngram_b.reset_slots(idx)
        self.assertTrue(torch.equal(ngram_a.context, ngram_b.context))

    def test_qsa_indexer_forward_xpu_and_npu_accept_selected_rows(self):
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        indexer = QSAIndexer.__new__(QSAIndexer)
        seen = []
        indexer._forward_impl = lambda *args, selected_rows=None, **kwargs: seen.append(
            selected_rows
        )
        sel = torch.tensor([1, 3], dtype=torch.int64)
        indexer.forward_xpu(None, None, None, None, selected_rows=sel)
        indexer.forward_npu(None, None, None, None, selected_rows=sel)
        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0], sel)
        self.assertIs(seen[1], sel)

    def test_selected_layer_rows_guards_gathered_and_input_scattered(self):
        mtp = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
        mtp.model = SimpleNamespace(start_layer=0, end_layer=1)
        select_idx = torch.tensor([1, 3], dtype=torch.int64)
        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            attn_cp_metadata=None,
            spec_info=EagleDraftExtendInput(select_index=select_idx),
        )
        parallel = SimpleNamespace(attn_dp_enabled=False)
        with (
            patch(
                "sglang.srt.models.qwen4_exp_mtp.get_parallel", return_value=parallel
            ),
            patch(
                "sglang.srt.models.qwen4_exp_mtp.get_attn_backend", return_value=backend
            ),
            patch(
                "sglang.srt.layers.dp_attention.require_gathered_buffer",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.layer_boundary.layout.input_scattered_configured",
                return_value=False,
            ),
        ):
            self.assertIs(mtp._selected_layer_rows(batch), select_idx)

        with (
            patch(
                "sglang.srt.models.qwen4_exp_mtp.get_parallel", return_value=parallel
            ),
            patch(
                "sglang.srt.layers.dp_attention.require_gathered_buffer",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.layer_boundary.layout.input_scattered_configured",
                return_value=False,
            ),
        ):
            self.assertIsNone(mtp._selected_layer_rows(batch))

        with (
            patch(
                "sglang.srt.models.qwen4_exp_mtp.get_parallel", return_value=parallel
            ),
            patch(
                "sglang.srt.layers.dp_attention.require_gathered_buffer",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.layer_boundary.layout.input_scattered_configured",
                return_value=True,
            ),
        ):
            self.assertIsNone(mtp._selected_layer_rows(batch))


if __name__ == "__main__":
    unittest.main(verbosity=3)
