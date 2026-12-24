"""Qwen4 PLE verify padding must not overwrite live request state, and an aborted
forward leaves no prefetch pending."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4QSAIdle(CustomTestCase):
    def test_padded_idle_after_prefill_projects_zeros_without_sparse_work(self):
        # A draft rank can still have the prior prefill's request mapping.
        # No indexer or sparse kernel may consume it on padded IDLE rows.
        def live_indices(hidden, positions, batch):
            self.assertIsNone(batch._original_forward_mode)
            return positions[:, None]

        def sparse_attention(q, k, v, batch, topk_indices):
            return q[:, :6] + topk_indices

        layer = SimpleNamespace(
            is_qsa=True,
            q_size=6,
            kv_fp4_quant=False,
            alt_stream=None,
            _prepare_qkv_gate=lambda **kw: (kw["hidden_states"], None, None, None),
            _compute_qsa_topk_indices=live_indices,
            attn=sparse_attention,
            o_proj=lambda x: (x + 1, None),
        )
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(8),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([8]),
            out_cache_loc=torch.arange(8),
            seq_lens_sum=8,
        )
        forward = qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention
        with patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False):
            live = forward(layer, torch.arange(8), torch.ones(8, 8), batch)
        torch.testing.assert_close(live, (torch.arange(8.0) + 2)[:, None].expand(8, 6))

        batch._original_forward_mode = ForwardMode.IDLE
        layer.alt_stream = object()
        for mode in (
            ForwardMode.IDLE,
            ForwardMode.EXTEND,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DECODE,
        ):
            batch.forward_mode = mode
            for rows in (0, 3):
                with self.subTest(mode=mode, rows=rows):
                    hidden = torch.full((rows, 8), float("nan"), dtype=torch.bfloat16)
                    output = forward(layer, torch.arange(rows), hidden, batch)
                    torch.testing.assert_close(output, hidden.new_ones(rows, 6))


class TestQwen4PLEVerifyPadding(CustomTestCase):
    @contextmanager
    def _case(self, pp_spec, lengths, padding_slot=-1, with_cache_loc=True):
        width, pool_size, channels, history = 3, 6, 2, 2
        conv = ShortConvPool(
            size=pool_size,
            state_shape=(channels, history),
            layer_ids=[0],
            dtype=torch.float32,
            device="cpu",
            spec_state_size=pool_size,
            speculative_num_draft_tokens=width,
        )
        ngram = NGramPool(
            size=pool_size,
            context_len=history,
            eos_token_id=17,
            device="cpu",
            spec_state_size=pool_size,
            speculative_num_draft_tokens=width,
        )
        state = conv.layer_cache(0)
        state.copy_(torch.arange(state.numel()).reshape_as(state))
        conv.layer_intermediate_cache(0).fill_(-99)
        ngram.context.copy_(
            torch.arange(ngram.context.numel()).reshape_as(ngram.context)
        )
        ngram.intermediate_context.fill_(-99)
        fb = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=3,
            input_ids=torch.arange(1, 10),
            req_pool_indices=torch.tensor([4, pool_size, 0]),
            seq_lens=torch.tensor([9, 9, 0]),
            seq_lens_sum=18,
            out_cache_loc=torch.tensor([1, 2, 3, 4, 5, 6, 0, 0, 0])
            if with_cache_loc
            else None,
            extend_seq_lens=None if lengths is None else torch.tensor(lengths),
            spec_info=SimpleNamespace(draft_token_num=width, topk=1),
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=conv, view_layer_id=0),
            part_view=lambda _: ngram,
            wait_for_part=lambda _: None,
        )
        backend = SimpleNamespace(
            forward_state_slots=lambda *_: SimpleNamespace(
                working=torch.tensor([3, 5, padding_slot])
            )
        )
        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(pp_spec),
            patch.object(
                qwen4_exp,
                "get_req_to_token_pool",
                return_value=SimpleNamespace(size=pool_size),
            ),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(qwen4_exp, "get_attn_backend", return_value=backend),
        ):
            batch = qwen4_exp._prepare_ple_batch(
                fb.input_ids, fb, ngram_size=history + 1, ngram_eos_token_id=17
            )
            yield SimpleNamespace(fb=fb, batch=batch, conv=conv, ngram=ngram)

    def test_verify_padding_masks_tokens_without_length_metadata(self):
        for padding_slot, with_cache_loc in ((-1, True), (5, True), (-1, False)):
            with (
                self.subTest(padding_slot=padding_slot, with_cache_loc=with_cache_loc),
                self._case(True, None, padding_slot, with_cache_loc) as case,
            ):
                self.assertEqual(case.batch.lengths.tolist(), [3, 3, 3])
                self.assertEqual(case.batch.state_indices.tolist(), [3, 5, 0])
                self.assertEqual(
                    case.batch.valid_tokens.tolist(), [True] * 6 + [False] * 3
                )
                self.assertEqual(case.batch.ngram_context[-1, -3:].tolist(), [17] * 3)

    def test_decode_padding_keeps_dummy_state_in_both_paths(self):
        for fast in (False, True):
            for padding_slot in (-1, 5):
                with (
                    self.subTest(fast=fast, padding_slot=padding_slot),
                    self._case(False, None, padding_slot) as case,
                    envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.override(fast),
                ):
                    case.fb.forward_mode = ForwardMode.DECODE
                    case.fb.input_ids = torch.tensor([101, 102, 103])
                    case.fb.out_cache_loc = torch.tensor([1, 2, 0])
                    case.fb.spec_info = None
                    batch = qwen4_exp._prepare_ple_batch(
                        case.fb.input_ids,
                        case.fb,
                        ngram_size=3,
                        ngram_eos_token_id=17,
                    )
                    self.assertEqual(batch.state_indices.tolist(), [3, 5, 0])
                    self.assertEqual(batch.valid_tokens.tolist(), [True, True, False])
                    torch.testing.assert_close(
                        batch.ngram_context[:2],
                        torch.cat(
                            (case.ngram.context[[3, 5]], case.fb.input_ids[:2, None]),
                            dim=1,
                        ),
                    )

    def test_unfused_verify_preserves_maximum_request_row(self):
        for pp_spec in (False, True):
            for lengths in (None, [3, 3, 0], [2, 1, 0]):
                with (
                    self.subTest(pp_spec=pp_spec, lengths=lengths),
                    self._case(pp_spec, lengths) as case,
                ):
                    batch = case.batch
                    state = case.conv.layer_cache(0)
                    before = state.clone()
                    x = torch.arange(1, 19, dtype=torch.float32).reshape(9, 2)
                    layer = SimpleNamespace(
                        layer_id=0,
                        conv_channels=2,
                        short_conv_state_len=2,
                        short_conv_dilation=1,
                        conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
                    )
                    qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, case.fb, batch)
                    full = torch.cat(
                        (before[[3, 5]], x[:6].reshape(2, 3, 2).transpose(1, 2)), dim=2
                    )
                    expected = full.unfold(2, 2, 1)[:, :, 1:4].permute(0, 2, 1, 3)
                    counts = [3, 3] if lengths is None else lengths[:2]
                    valid = torch.arange(3)[None, :] < torch.tensor(counts)[:, None]
                    expected = torch.where(valid[:, :, None, None], expected, 0)
                    rows = [4, 6] if pp_spec else [0, 1]
                    torch.testing.assert_close(
                        case.conv.layer_intermediate_cache(0)[rows], expected
                    )
                    scratch = case.conv.layer_intermediate_cache(0)
                    self.assertTrue(scratch[0 if pp_spec else 2].eq(0).all())
                    untouched = [1, 2, 3, 5] if pp_spec else [3, 4, 5, 6]
                    self.assertTrue(scratch[untouched].eq(-99).all())
                    torch.testing.assert_close(state, before)

    def test_ngram_verify_preserves_maximum_request_row(self):
        for pp_spec in (False, True):
            for lengths in (None, [3, 3, 0], [2, 1, 0]):
                with (
                    self.subTest(pp_spec=pp_spec, lengths=lengths),
                    self._case(pp_spec, lengths) as case,
                ):
                    before = case.ngram.context.clone()
                    qwen4_exp._commit_ple_batch(case.batch, case.fb)
                    contexts = torch.cat(
                        (before[[3, 5]], case.fb.input_ids[:6].reshape(2, 3)), dim=1
                    )
                    expected = contexts.unfold(1, 2, 1)[:, 1:]
                    counts = [3, 3] if lengths is None else lengths[:2]
                    valid = torch.arange(3)[None, :] < torch.tensor(counts)[:, None]
                    expected = torch.where(valid[:, :, None], expected, 17)
                    rows = [4, 6] if pp_spec else [0, 1]
                    torch.testing.assert_close(
                        case.ngram.intermediate_context[rows], expected
                    )
                    scratch = case.ngram.intermediate_context
                    self.assertTrue(scratch[0 if pp_spec else 2].eq(17).all())
                    untouched = [1, 2, 3, 5] if pp_spec else [3, 4, 5, 6]
                    self.assertTrue(scratch[untouched].eq(-99).all())
                    torch.testing.assert_close(case.ngram.context, before)


class _FailingLayer:
    ple = None

    @contextmanager
    def hc_norms(self, prepared_input, next_reader):
        yield SimpleNamespace(output=None)

    def __call__(self, **kwargs):
        raise RuntimeError("layer failed")


class TestQwen4ExpAbortedForward(CustomTestCase):
    def test_a_forward_that_raises_drops_the_next_layers_prefetch(self):
        ple = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        torch.nn.Module.__init__(ple)
        ple._prefetch_state = None
        ple._prefetch_stream = "prefetch stream"
        waited = []

        def start_prefetch(batch, forward_batch):
            ple._prefetch_state = "pending"

        ple.start_prefetch = start_prefetch
        model = qwen4_exp.Qwen4ExpModel.__new__(qwen4_exp.Qwen4ExpModel)
        torch.nn.Module.__init__(model)
        model.layers = [_FailingLayer(), SimpleNamespace(ple=ple)]
        model._start_layer, model._end_layer = 0, 2
        model.has_ple = True
        model.ple_ngram_size = model.ple_ngram_eos_token_id = None
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True)
        )
        with (
            patch.object(qwen4_exp.residual_batch, "start"),
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
            patch.object(qwen4_exp, "_prepare_ple_batch", return_value=None),
            patch.object(
                qwen4_exp.torch,
                "get_device_module",
                return_value=SimpleNamespace(
                    current_stream=lambda: SimpleNamespace(wait_stream=waited.append)
                ),
            ),
            self.assertRaisesRegex(RuntimeError, "layer failed"),
        ):
            model.forward(
                input_ids=torch.zeros(1, dtype=torch.long),
                positions=None,
                forward_batch=forward_batch,
                inputs_embeds=torch.zeros(1, 1),
            )
        self.assertIsNone(ple._prefetch_state)
        self.assertEqual(waited, ["prefetch stream"])


class TestQwen4PLENgramHashDispatch(CustomTestCase):
    def test_prefill_compute_ngram_ids_uses_fused_kernel(self):
        emb = qwen4_exp.Qwen4ExpNGramEmbedding.__new__(qwen4_exp.Qwen4ExpNGramEmbedding)
        torch.nn.Module.__init__(emb)
        emb.ngram_size = 3
        emb.heads_per_ngram = 8
        emb.ngram_heads = 16
        emb.eos_token_id = 17
        emb.enable_ple_fusion = True
        emb.register_buffer(
            "layer_multipliers", torch.tensor([3, 5, 7], dtype=torch.long)
        )
        emb.register_buffer(
            "ngram_heads_vocab_sizes", torch.full((16,), 97, dtype=torch.long)
        )
        emb.register_buffer(
            "ngram_heads_offsets", torch.arange(16, dtype=torch.long) * 97
        )

        ngram_context = torch.arange(20, dtype=torch.long).reshape(2, 10)
        batch = SimpleNamespace(
            mode=ForwardMode.EXTEND,
            ngram_context=ngram_context,
            req_indices=torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
            token_offsets=torch.tensor([0, 1, 2, 0, 1], dtype=torch.long),
            use_decode_fast_path=False,
        )
        sentinel = torch.full((5, 16), 123, dtype=torch.long)
        pool = SimpleNamespace(ple_window_cache=None)
        with (
            patch.object(qwen4_exp, "get_req_to_token_pool", return_value=pool),
            patch(
                "sglang.kernels.ops.embeddings.qwen4_ngram.can_fuse_qwen4_ngram_hash",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.embeddings.qwen4_ngram.fused_qwen4_ngram_hash",
                return_value=sentinel,
            ) as mock_fused,
        ):
            out = emb.compute_ngram_ids(batch)
        self.assertIs(out, sentinel)
        self.assertEqual(mock_fused.call_count, 1)
        self.assertIsNotNone(pool.ple_window_cache)
        self.assertIsNone(pool.ple_window_cache[2])


if __name__ == "__main__":
    unittest.main()
