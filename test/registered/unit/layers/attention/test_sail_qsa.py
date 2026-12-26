"""SAIL QSA query alignment and idle-rank graph replay."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qsa import mqa
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    set_tc_piecewise_forward_context,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


def _batch():
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.arange(2),
        req_pool_indices=torch.arange(2),
        seq_lens=torch.tensor([8, 16], dtype=torch.int32),
        out_cache_loc=torch.arange(2),
        seq_lens_sum=24,
        positions=torch.tensor([7, 15]),
    )


class TestSailQSA(CustomTestCase):
    def test_grouped_decode_head_alignment(self):
        for sail, hip, expected in (
            (False, False, (8, 8, 16)),
            (False, True, (8, 8, 16)),
            (True, False, (16, 16, 16)),
        ):
            with (
                self.subTest(sail=sail, hip=hip),
                patch.object(mqa, "is_sail", return_value=sail),
                patch.object(mqa, "is_hip", return_value=hip),
            ):
                self.assertEqual(
                    tuple(
                        mqa._qsa_decode_padded_heads(heads, grouped=True)
                        for heads in (4, 8, 16)
                    ),
                    expected,
                )

    def test_zero_padding_preserves_head_sum_and_reuses_aligned_query(self):
        for sail, hip, heads, padded in (
            (False, False, 8, 8),
            (False, True, 8, 16),
            (True, False, 4, 16),
            (True, False, 16, 16),
            (True, False, 24, 32),
        ):
            with self.subTest(sail=sail, hip=hip, heads=heads):
                self._check_decode(sail, hip, heads, padded)

    def _check_decode(self, sail, hip, heads, padded):
        q = (
            (torch.arange(2 * heads * 128) % 7 - 3)
            .reshape(2, heads, 128)
            .to(torch.bfloat16)
        )
        cache = (
            (torch.arange(4 * 8 * 128) % 11 - 5)
            .reshape(4, 8, 1, 128)
            .to(torch.bfloat16)
        )
        table = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
        lengths = torch.tensor([5, 13], dtype=torch.int32)

        def execute(q_kernel, k_kernel, pages, lens, output, scale):
            self.assertEqual(q_kernel.shape, (2, 1, padded, 128))
            torch.testing.assert_close(q_kernel[:, 0, :heads], q)
            self.assertFalse(torch.count_nonzero(q_kernel[:, 0, heads:]).item())
            if heads == padded:
                self.assertEqual(q_kernel.data_ptr(), q.data_ptr())
            output.copy_(
                mqa.torch_qsa_mqa_decode(
                    q_kernel[:, 0], k_kernel, pages, lens, 20, scale
                )
            )

        def factory(**kwargs):
            self.assertEqual(kwargs["heads"], padded)
            return execute

        with (
            patch.object(mqa, "is_sail", return_value=sail),
            patch.object(mqa, "is_hip", return_value=hip),
            patch.object(mqa, "is_gfx95_supported", return_value=False),
            patch.object(mqa, "_decode_ctas_per_row", return_value=1),
            patch.object(mqa, "HAS_TILELANG", True),
            patch.object(mqa, "_tilelang_qsa_mqa_decode_kernel", factory, create=True),
        ):
            actual = mqa.tilelang_qsa_mqa_decode(q, cache, table, lengths, 20, 3.0)
        torch.testing.assert_close(
            actual, mqa.torch_qsa_mqa_decode(q, cache, table, lengths, 20, 3.0)
        )

    def test_paged_query_alignment_does_not_change_prefill(self):
        def project(hidden, positions, *, q_heads_padded, **kwargs):
            return torch.zeros(2, q_heads_padded or 8, 128), None, True

        indexer = SimpleNamespace(
            layer_id=0,
            index_n_heads=8,
            project_qk=project,
            update_key_state_and_compress=lambda *args, **kwargs: None,
            select_decode_tokens=lambda q, *args, **kwargs: q,
            select_prefill_tokens=lambda q, *args, **kwargs: q,
        )
        indexer._project_and_store_keys = MethodType(
            QSAIndexer._project_and_store_keys, indexer
        )
        batch = _batch()
        metadata = SimpleNamespace(
            decode_logical_positions=batch.positions,
            get_token_to_batch_idx=lambda: batch.req_pool_indices,
            pending_ring_slots=batch.out_cache_loc,
            token_to_kv_pool=None,
            prefill_tp_layout=None,
            is_cuda_graph=False,
            get_decode_mqa_inputs=lambda _: (None, None, batch.seq_lens, 20),
            get_seqlens_int32=lambda: batch.seq_lens,
            prefill_max_row_keys=lambda _: 20,
            get_prefill_mqa_inputs=lambda *args, **kwargs: (
                None,
                None,
                None,
                batch.seq_lens,
            ),
        )
        for mode, heads in (
            (ForwardMode.DECODE, 16),
            (ForwardMode.TARGET_VERIFY, 16),
            (ForwardMode.DRAFT_EXTEND_V2, 16),
            (ForwardMode.EXTEND, 8),
        ):
            with self.subTest(mode=mode):
                batch.forward_mode = mode
                query = QSAIndexer._forward_impl(
                    indexer, torch.zeros(2, 4), batch.positions, batch, metadata
                )
                self.assertEqual(query.shape, (2, heads, 128))

    def test_idle_rank_clears_the_bridge_without_reading_stale_metadata(self):
        from sglang.srt.models.qwen4_exp import _breakable_qsa_indexer

        batch = _batch()
        topk = torch.full((2, 8), 5, dtype=torch.int32)

        def compute(*, forward_batch, **kwargs):
            self.assertNotEqual(forward_batch.global_num_token_non_padded_cpu, 0)
            return topk

        layer = SimpleNamespace(_compute_qsa_topk_indices_eager=compute)
        with set_tc_piecewise_forward_context(batch, [], None, [], []):
            for tokens in (2, 0, None):
                with self.subTest(tokens=tokens):
                    batch.global_num_token_non_padded_cpu = tokens
                    bridge = torch.full((48, 8), 7, dtype=torch.int32)
                    _breakable_qsa_indexer.__wrapped__(
                        layer, torch.empty(48, 4), torch.arange(48), bridge
                    )
                    expected = torch.zeros_like(bridge)
                    if tokens != 0:
                        expected[:2] = topk
                    torch.testing.assert_close(bridge, expected)
            batch.global_num_token_non_padded_cpu = 0
            with self.assertRaisesRegex(AssertionError, "bridge not allocated"):
                _breakable_qsa_indexer.__wrapped__(layer, None, None, None)


if __name__ == "__main__":
    unittest.main()
