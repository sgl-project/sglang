"""Unit tests for QSA draft-extend selected rows and no-sync PLE reset."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer  # noqa: E402
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (  # noqa: E402
    QwenSparseAttnBackend,
)
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.models import qwen4_exp_mtp  # noqa: E402
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput  # noqa: E402


def _make_mtp(model, *, hc_count=1, logits_processor=None):
    """A real draft model around `model`; inputs pass through embedding and fusion."""
    config = SimpleNamespace(
        hidden_size=4,
        hc_count=hc_count,
        vocab_size=16,
        num_experts=4,
        rms_norm_eps=1e-6,
    )
    with (
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_parallel().override(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            enable_dp_lm_head=False,
        ),
        patch.object(qwen4_exp_mtp, "Qwen4ExpModel", lambda *a, **k: model),
        patch.object(qwen4_exp_mtp, "ParallelLMHead", lambda *a, **k: None),
        patch.object(
            qwen4_exp_mtp, "LogitsProcessor", lambda *a, **k: logits_processor
        ),
    ):
        mtp = qwen4_exp_mtp.Qwen4ExpForCausalLMMTP(config)
    mtp._prepare_input_embeds = lambda ids, fb, emb: torch.ones(ids.numel(), 4)
    mtp._mtp_input_fusion = lambda emb, hid: emb + hid
    return mtp


class TestQSADraftExtendOpts(CustomTestCase):
    def test_selected_draft_extend_rows_gating(self):
        select_idx = torch.tensor([1, 4], dtype=torch.int64)
        spec_info = EagleDraftExtendInput(select_index=select_idx)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_info,
            attn_cp_metadata=None,
        )

        backend = QwenSparseAttnBackend()
        hip_flag = "sglang.srt.layers.attention.qwen_sparse_attn_backend._is_hip"
        with patch(hip_flag, False):
            self.assertIs(backend.selected_draft_extend_rows(batch), select_idx)
        # HIP keeps the full-row draft extend.
        with patch(hip_flag, True):
            self.assertIsNone(backend.selected_draft_extend_rows(batch))
        # So does the NPU block path, whose block plan covers every query row.
        backend.use_npu_qsa_block_path = True
        with patch(hip_flag, False):
            self.assertIsNone(backend.selected_draft_extend_rows(batch))
        backend.use_npu_qsa_block_path = False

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
        # Two requests use the same logical positions but disjoint physical slots.
        select_idx = torch.tensor([1, 3])
        slots = torch.tensor([[3, 4], [1, 2]])
        k = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [2.0, 0.0]]).view(4, 1, 2)
        v = torch.arange(8, dtype=torch.float32).view(4, 1, 2)
        keys = torch.zeros(5, 1, 2)
        values = torch.zeros_like(keys)
        stored = []

        def store(layer, loc, key, value):
            stored.append(loc)
            keys[loc] = key
            values[loc] = value

        cache = SimpleNamespace(
            key=lambda: keys,
            value=lambda: values,
            store=store,
            view=SimpleNamespace(quant_method=None),
        )
        backend = QwenSparseAttnBackend()
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(layer=lambda _: cache, read=lambda _: cache)
        )
        backend.forward_metadata = SimpleNamespace(
            token_to_batch_idx=torch.arange(4, dtype=torch.int32),
            sequence_lengths=torch.tensor([1, 2, 1, 2], dtype=torch.int32),
            token_slot_table=slots.repeat_interleave(2, dim=0),
            is_cuda_graph=False,
        )
        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=2, head_dim=2, v_head_dim=2, scaling=1.0
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=EagleDraftExtendInput(select_index=select_idx, kv_cached_rows=0),
            attn_cp_metadata=None,
            out_cache_loc=slots.flatten(),
        )
        q = torch.eye(4)
        topk = torch.tensor([[0, -1], [0, 1], [0, -1], [0, 1]], dtype=torch.int32)
        selected = backend.forward_extend(
            q, k, v, layer, batch, topk_indices=topk[select_idx]
        )
        self.assertEqual(len(stored), 1)
        torch.testing.assert_close(selected[[0, 2]], torch.zeros(2, 4))

        batch.spec_info = EagleDraftExtendInput(select_index=None)
        full = backend.forward_extend(
            q, k, v, layer, batch, save_kv_cache=False, topk_indices=topk
        )
        expected = full[select_idx]
        # Disjoint value ranges expose swaps even if both paths use the wrong table.
        self.assertTrue(torch.all(expected[0] < expected[1]))
        torch.testing.assert_close(selected[select_idx], expected)

        batch.spec_info = EagleDraftExtendInput(
            select_index=select_idx, kv_cached_rows=4
        )
        cached = backend.forward_extend(
            q[select_idx], None, None, layer, batch, topk_indices=topk[select_idx]
        )
        self.assertEqual(len(stored), 1)
        torch.testing.assert_close(cached, expected)

    def test_forward_selected_rows_slices_2d_mrope_positions(self):
        """The selected-row draft extend takes M-RoPE positions, like the full one."""
        kv_positions = []
        seen_positions = []

        class FakeModel:
            def forward_kv_only(self, positions, forward_batch, hidden_states):
                kv_positions.append(positions)

            def __call__(self, ids, positions, forward_batch, hidden_states):
                seen_positions.append(positions.clone())
                return hidden_states, None, []

        mtp = _make_mtp(
            FakeModel(),
            logits_processor=lambda ids, hid, head, meta: SimpleNamespace(
                next_token_logits=hid
            ),
        )
        select_idx = torch.tensor([1, 3], dtype=torch.int64)
        positions_2d = torch.arange(15, dtype=torch.int64).reshape(3, 5)
        spec_info = EagleDraftExtendInput(
            hidden_states=torch.zeros(5, 4), select_index=select_idx
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_info,
            mrope_positions=positions_2d,
        )
        mtp.is_mrope_enabled = True
        mtp._selected_layer_rows = lambda forward_batch: select_idx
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
            mtp.forward(torch.arange(5), torch.arange(5), batch)
        self.assertIs(kv_positions[0], positions_2d)
        self.assertEqual(seen_positions[0].shape, (3, 2))
        torch.testing.assert_close(seen_positions[0], positions_2d[:, select_idx])

    def test_forward_extend_selected_rows_keeps_fp8_paged_output_until_finish(self):
        select_idx = torch.tensor([1, 3], dtype=torch.int64)
        backend = QwenSparseAttnBackend()
        fp8_result = torch.ones((2, 4), dtype=torch.float8_e4m3fn)
        backend._forward_paged_attention = lambda *args, **kwargs: fp8_result
        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=2, head_dim=2, v_head_dim=2, scaling=1.0
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=EagleDraftExtendInput(select_index=select_idx, kv_cached_rows=0),
            attn_cp_metadata=None,
            out_cache_loc=torch.arange(4),
        )
        q = torch.zeros((4, 4), dtype=torch.bfloat16)
        topk = torch.zeros((2, 2), dtype=torch.int32)
        raw = backend._forward_extend(
            q, None, None, layer, batch, save_kv_cache=False, topk_indices=topk
        )
        self.assertEqual(raw.dtype, torch.float8_e4m3fn)
        output = backend.forward_extend(
            q, None, None, layer, batch, save_kv_cache=False, topk_indices=topk
        )
        self.assertEqual(output.dtype, torch.bfloat16)
        torch.testing.assert_close(
            output[[0, 2]], torch.zeros((2, 4), dtype=torch.bfloat16)
        )
        torch.testing.assert_close(
            output[select_idx], torch.ones((2, 4), dtype=torch.bfloat16)
        )

    def test_forward_selected_rows_skips_lm_head_when_hidden_only(self):
        logits_called = False

        def fail_logits(*args, **kwargs):
            nonlocal logits_called
            logits_called = True
            raise AssertionError("logits_processor should be skipped")

        hc_out = torch.arange(16, dtype=torch.float32).reshape(2, 8)

        class FakeModel:
            def forward_kv_only(self, positions, forward_batch, hidden_states):
                pass

            def __call__(self, ids, positions, forward_batch, hidden_states):
                return hidden_states, hc_out, []

        mtp = _make_mtp(FakeModel(), hc_count=2, logits_processor=fail_logits)
        mtp.draft_extend_hidden_only = True
        select_idx = torch.tensor([1, 3], dtype=torch.int64)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=EagleDraftExtendInput(
                hidden_states=torch.zeros(5, 4), select_index=select_idx
            ),
        )
        with patch(
            "sglang.srt.models.qwen4_exp_mtp.get_global_expert_distribution_recorder",
            return_value=SimpleNamespace(disable_this_region=lambda: nullcontext()),
        ):
            out = mtp._forward_selected_rows(
                torch.arange(5), torch.arange(5), batch, select_idx
            )
        self.assertFalse(logits_called)
        self.assertIsNone(out.next_token_logits)
        torch.testing.assert_close(out.hidden_states, hc_out)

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
        config = SimpleNamespace(
            hidden_size=32,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=8,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            rms_norm_eps=1e-6,
        )
        # The forward is stubbed below; RoPE only has to fit the index head.
        rotary_emb = SimpleNamespace(rotary_dim=8)
        with get_context().override_server_args(model_path="dummy", device="cpu"):
            indexer = QSAIndexer(config, layer_id=0, rotary_emb=rotary_emb)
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
        mtp = _make_mtp(SimpleNamespace(start_layer=0, end_layer=1))
        select_idx = torch.tensor([1, 3], dtype=torch.int64)
        backend = QwenSparseAttnBackend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            attn_cp_metadata=None,
            spec_info=EagleDraftExtendInput(select_index=select_idx),
        )
        parallel = SimpleNamespace(attn_dp_enabled=False)
        for gathered, scattered, expected in (
            (False, False, select_idx),
            (True, False, None),
            (False, True, None),
        ):
            with (
                self.subTest(gathered=gathered, scattered=scattered),
                patch.object(qwen4_exp_mtp, "get_parallel", return_value=parallel),
                patch.object(qwen4_exp_mtp, "get_attn_backend", return_value=backend),
                patch.object(
                    qwen4_exp_mtp, "require_gathered_buffer", return_value=gathered
                ),
                patch.object(
                    qwen4_exp_mtp, "input_scattered_configured", return_value=scattered
                ),
            ):
                self.assertIs(mtp._selected_layer_rows(batch), expected)


if __name__ == "__main__":
    unittest.main()
