"""Qwen4 PLE verify must preserve request state and draft-tree ancestry."""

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
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4PLETreeContexts(CustomTestCase):
    def test_single_branch_matches_contiguous_windows(self):
        history = torch.tensor([[90, 91]])
        tokens = torch.tensor([[1, 2, 3, 4]])
        parents = torch.tensor([[-1, 0, 1, 2]])

        actual = qwen4_exp._build_tree_windows(history, tokens, parents)
        expected = torch.cat((history, tokens), dim=1).unfold(1, 3, 1)

        torch.testing.assert_close(actual, expected)

    def test_multi_branch_windows_follow_each_nodes_ancestors(self):
        history = torch.tensor([[90, 91]])
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
        next_token = torch.tensor([[1, 3, 5, -1, -1, -1]])
        next_sibling = torch.tensor([[-1, 2, -1, 4, -1, -1]])

        parents = qwen4_exp._tree_parent_indices(next_token, next_sibling)
        actual = qwen4_exp._build_tree_windows(history, tokens, parents)

        self.assertEqual(parents.tolist(), [[-1, 0, 0, 1, 1, 2]])
        self.assertEqual(
            actual.tolist(),
            [[[90, 91, 1], [91, 1, 2], [91, 1, 3], [1, 2, 4], [1, 2, 5], [1, 3, 6]]],
        )

    def test_root_boundary_and_partial_rows_use_prefix_or_eos(self):
        eos = 17
        history = torch.tensor([[80, 81], [90, 91]])
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, eos, eos]])
        parents = torch.tensor([[-1, 0, 0, 1], [-1, 0, 1, 2]])
        valid = torch.tensor([[True, True, True, True], [True, True, False, False]])

        actual = qwen4_exp._build_tree_windows(history, tokens, parents)
        actual = torch.where(valid[:, :, None], actual, eos)

        self.assertEqual(actual[0, 0].tolist(), [80, 81, 1])
        self.assertEqual(actual[0, 2].tolist(), [81, 1, 3])
        self.assertEqual(actual[1, 1].tolist(), [91, 5, 6])
        self.assertEqual(actual[1, 2:].tolist(), [[eos] * 3, [eos] * 3])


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
    def _case(
        self,
        pp_spec,
        lengths,
        padding_slot=-1,
        with_cache_loc=True,
        spec_algorithm=None,
        spec_info=None,
        tree_links=None,
    ):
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
            spec_algorithm=spec_algorithm,
            spec_info=spec_info or SimpleNamespace(draft_token_num=width, topk=1),
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=conv, view_layer_id=0),
            part_view=lambda _: ngram,
            wait_for_part=lambda _: None,
        )
        backend = SimpleNamespace(
            forward_state_slots=lambda *_: SimpleNamespace(
                working=torch.tensor([3, 5, padding_slot])
            ),
            linear_attn_backend=SimpleNamespace(
                forward_metadata=SimpleNamespace(
                    retrieve_next_token=None if tree_links is None else tree_links[0],
                    retrieve_next_sibling=None if tree_links is None else tree_links[1],
                )
            ),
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

    def test_ngram_tree_topk_greater_than_one_uses_branch_contexts(self):
        next_token = torch.tensor([[1, -1, -1], [1, -1, -1], [1, -1, -1]])
        next_sibling = torch.tensor([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
        spec_info = NgramVerifyInput(
            custom_mask=torch.ones(27, dtype=torch.bool),
            retrieve_next_token=next_token,
            retrieve_next_sibling=next_sibling,
            draft_token_num=3,
        )
        with self._case(
            False,
            [3, 2, 0],
            spec_algorithm=SpeculativeAlgorithm.NGRAM,
            spec_info=spec_info,
            tree_links=(next_token, next_sibling),
        ) as case:
            self.assertEqual(case.batch.tree_parent_indices.tolist(), [[-1, 0, 0]] * 3)
            self.assertEqual(
                case.batch.ngram_context[0].tolist(),
                [[6, 7, 1], [7, 1, 2], [7, 1, 3]],
            )
            self.assertEqual(
                case.batch.ngram_context[1].tolist(),
                [[10, 11, 4], [11, 4, 5], [17, 17, 17]],
            )
            self.assertEqual(case.batch.ngram_context[2].tolist(), [[17] * 3] * 3)

            x = torch.arange(1, 19, dtype=torch.float32).reshape(9, 2)
            layer = SimpleNamespace(
                layer_id=0,
                conv_channels=2,
                short_conv_state_len=2,
                short_conv_dilation=1,
                conv1d=SimpleNamespace(weight=torch.ones(2, 1, 3)),
            )
            qwen4_exp.Qwen4ExpPLELayer._short_conv(layer, x, case.fb, case.batch)
            self.assertEqual(
                case.conv.layer_intermediate_cache(0)[0].tolist(),
                [[[13, 1], [15, 2]], [[1, 3], [2, 4]], [[1, 5], [2, 6]]],
            )
            self.assertEqual(
                case.conv.layer_intermediate_cache(0)[1].tolist(),
                [[[21, 7], [23, 8]], [[7, 9], [8, 10]], [[0, 0], [0, 0]]],
            )

            qwen4_exp._commit_ple_batch(case.batch, case.fb)
            torch.testing.assert_close(
                case.ngram.intermediate_context[:3],
                case.batch.ngram_context[:, :, 1:],
            )

    def test_non_ngram_tree_remains_rejected(self):
        spec_info = SimpleNamespace(draft_token_num=3, topk=2)
        with self.assertRaisesRegex(NotImplementedError, "supports only topk=1"):
            with self._case(False, [3, 3, 0], spec_info=spec_info):
                pass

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

    def test_decode_padding_keeps_dummy_state(self):
        for as_extend in (False, True):
            for padding_slot in (-1, 5):
                with (
                    self.subTest(as_extend=as_extend, padding_slot=padding_slot),
                    self._case(False, None, padding_slot) as case,
                ):
                    case.fb.forward_mode = ForwardMode.DECODE
                    if as_extend:
                        # DP attention can present a decode batch as a one-token extend.
                        case.fb._original_forward_mode = ForwardMode.DECODE
                        case.fb.forward_mode = ForwardMode.EXTEND
                        case.fb.extend_seq_lens_cpu = [1, 1, 1]
                    case.fb.input_ids = torch.tensor([101, 102, 103])
                    case.fb.out_cache_loc = torch.tensor([1, 2, 0])
                    case.fb.spec_info = None
                    batch = qwen4_exp._prepare_ple_batch(
                        case.fb.input_ids,
                        case.fb,
                        ngram_size=3,
                        ngram_eos_token_id=17,
                    )
                    self.assertTrue(batch.use_decode_fast_path)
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


if __name__ == "__main__":
    unittest.main()
