"""Speculative graph metadata matches eager planning without changing addresses."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.mlu.attention.base_backend import MLUAttentionBackend
from sglang.srt.hardware_backend.mlu.attention.multi_step_backend import (
    MLUMultiStepDraftBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=5, suite="extra-test-1-mlu")


def make_backend():
    # The request pool reserves slots beyond model context for speculative rounds.
    slots = torch.arange(4 * 96, dtype=torch.int32).reshape(4, 96)
    slots[0].zero_()
    return MLUAttentionBackend(
        SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model=RadixAttention(
                num_heads=128,
                head_dim=128,
                scaling=128**-0.5,
                num_kv_heads=1,
                layer_id=0,
            ),
            page_size=24,  # Exercise the Torch page-table fallback on CPU.
            model_config=SimpleNamespace(context_len=32),
            req_to_token_pool=SimpleNamespace(req_to_token=slots),
            token_to_kv_pool=None,
            kv_cache_dtype=torch.bfloat16,
        )
    )


def make_batch(mode, bs, width):
    return SimpleNamespace(
        forward_mode=mode,
        ragged_verify_layout=None,
        batch_size=bs,
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        seq_lens=torch.tensor([width, 23, 47, 71][:bs], dtype=torch.int64),
        spec_info=SimpleNamespace(num_tokens_per_req=width),
    )


class TestMLUSpecGraphMetadata(CustomTestCase):
    def test_graph_plans_match_eager_across_modes_and_replays(self):
        for mode, width in (
            (ForwardMode.DECODE, 1),
            (ForwardMode.TARGET_VERIFY, 2),
            (ForwardMode.TARGET_VERIFY, 4),
            (ForwardMode.DRAFT_EXTEND_V2, 4),
        ):
            backend = make_backend()
            backend.init_cuda_graph_state(max_bs=4, max_num_tokens=4 * width)
            for bs in (1, 2, 4):
                with self.subTest(mode=mode, bs=bs, width=width):
                    batch = make_batch(mode, bs, width)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    meta = backend.forward_metadata
                    addresses = (meta.block_tables.data_ptr(), meta.seq_lens.data_ptr())
                    for replay in range(3):
                        original_lengths = batch.seq_lens.clone()
                        backend.init_forward_metadata(batch)
                        expected = backend.forward_metadata
                        backend.init_forward_metadata_out_graph(batch)
                        backend.init_forward_metadata_in_graph(batch)
                        meta = backend.forward_metadata
                        torch.testing.assert_close(
                            meta.block_tables, expected.block_tables
                        )
                        torch.testing.assert_close(meta.seq_lens, expected.seq_lens)
                        torch.testing.assert_close(batch.seq_lens, original_lengths)
                        self.assertEqual(
                            meta.uses_expanded_kv_rows, expected.uses_expanded_kv_rows
                        )
                        self.assertEqual(meta.max_seq_len_kv, expected.max_seq_len_kv)
                        self.assertGreaterEqual(
                            meta.max_seq_len_kv, meta.seq_lens.max().item()
                        )
                        self.assertEqual(
                            addresses,
                            (meta.block_tables.data_ptr(), meta.seq_lens.data_ptr()),
                        )
                        # A new request slot and a new page map must be read on replay.
                        batch.req_pool_indices.add_(1).remainder_(4)
                        batch.seq_lens.add_(1)
                        backend.req_to_token[1:].add_(backend.page_size)

    def test_padding_has_positive_context_lengths(self):
        for mode, width, expected in (
            (ForwardMode.DECODE, 1, [1]),
            (ForwardMode.DRAFT_EXTEND_V2, 4, [1, 2, 3, 4]),
        ):
            with self.subTest(mode=mode):
                backend = make_backend()
                backend.init_cuda_graph_state(max_bs=4, max_num_tokens=4 * width)
                batch = make_batch(mode, 4, width)
                batch.seq_lens.fill_(backend.get_cuda_graph_seq_len_fill_value())
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                backend.init_forward_metadata_in_graph(batch)
                torch.testing.assert_close(
                    backend.forward_metadata.seq_lens,
                    torch.tensor(expected * 4, dtype=torch.int32),
                )

    def test_multi_step_page_table_and_lengths_across_eager_and_replay(self):
        backend = make_backend()
        pool = SimpleNamespace(
            req_to_token=backend.req_to_token, row_width=backend.req_to_token.shape[1]
        )
        runner = SimpleNamespace(
            page_size=backend.page_size, req_to_token_pool=pool, use_mla_backend=False
        )
        with patch(
            "sglang.srt.hardware_backend.mlu.attention.multi_step_backend.create_mlu_backend",
            side_effect=lambda _: make_backend(),
        ):
            wrapper = MLUMultiStepDraftBackend(runner, topk=1, speculative_num_steps=4)
        wrapper.init_cuda_graph_state(max_bs=4, max_num_tokens=4)
        captured = {}
        for bs in (4, 2):
            batch = make_batch(ForwardMode.DECODE, bs, 1)
            wrapper.init_forward_metadata_out_graph(batch, in_capture=True)
            captured[bs] = [
                (
                    b.forward_metadata.block_tables.data_ptr(),
                    b.forward_metadata.seq_lens.data_ptr(),
                )
                for b in wrapper.attn_backends
            ]

        for rows, lengths in (
            ([2, 1], [15, 31]),
            ([1, 3, 2, 0], [28, 47, 8, 1]),
            ([1, 2], [59, 16]),
        ):
            batch = make_batch(ForwardMode.DECODE, len(rows), 1)
            batch.req_pool_indices = torch.tensor(rows)
            batch.seq_lens = torch.tensor(lengths)
            batch.seq_lens_cpu = batch.seq_lens_sum = None
            pool.req_to_token[1:].add_(backend.page_size)
            expected = (
                pool.req_to_token[rows, :: backend.page_size] // backend.page_size
            )
            for graph in (False, True):
                if graph:
                    wrapper.init_forward_metadata_out_graph(batch)
                    wrapper.init_forward_metadata_in_graph(batch)
                else:
                    wrapper.init_forward_metadata(batch)
                metas = [b.forward_metadata for b in wrapper.attn_backends]
                for step, meta in enumerate(metas, 1):
                    torch.testing.assert_close(meta.block_tables, expected)
                    torch.testing.assert_close(
                        meta.seq_lens, torch.tensor(lengths, dtype=torch.int32) + step
                    )
                    self.assertEqual(meta.max_seq_len_kv, pool.req_to_token.shape[1])
                    if graph:
                        self.assertEqual(
                            (meta.block_tables.data_ptr(), meta.seq_lens.data_ptr()),
                            captured[len(rows)][step - 1],
                        )
            self.assertEqual(batch.seq_lens.tolist(), lengths)


if __name__ == "__main__":
    unittest.main()
