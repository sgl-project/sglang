"""Regression tests for LongCat ngram token table reuse across EXTEND/MIXED/PREBUILT."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (  # noqa: E402
    NgramEmbeddingManager,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _apply_update(
    tokens,
    ne_token_table,
    row_indices,
    column_starts,
    req_lens,
    ignore_tokens=None,
):
    offset = 0
    for row, col, length in zip(
        row_indices.tolist(), column_starts.tolist(), req_lens.tolist()
    ):
        ne_token_table[row, col : col + length] = tokens[offset : offset + length]
        offset += length


def _make_req(origin_input_ids, output_ids=None, slot=1):
    return SimpleNamespace(
        origin_input_ids=list(origin_input_ids),
        output_ids=list(output_ids or []),
        kv=SimpleNamespace(req_pool_idx=slot),
    )


def _seed_stale_slot(manager, slot=1):
    batch_a = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[_make_req(range(7101, 7117), slot=slot)],
        prefix_lens=[0],
        extend_lens=[16],
        req_pool_indices=torch.tensor([slot], dtype=torch.int64),
        ne_token_table=None,
        ne_skip_token_table_update=None,
    )
    manager.prepare_for_forward(batch_a, chunked_req=None)


class TestNgramPrepareForForward(CustomTestCase):
    def test_mixed_prefill_slot_reuse_overwrites_stale_tokens(self):
        manager = NgramEmbeddingManager(
            enabled=True,
            table=torch.full((6, 32), -1, dtype=torch.int32),
            n=3,
        )
        req_b = _make_req(range(8801, 8809), slot=1)
        req_c = _make_req([21, 22, 23, 24], [25], slot=4)
        batch_c = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[req_c],
            prefix_lens=[0],
            extend_lens=[5],
            req_pool_indices=torch.tensor([4], dtype=torch.int64),
            ne_token_table=None,
            ne_skip_token_table_update=None,
        )
        batch_mixed = SimpleNamespace(
            forward_mode=ForwardMode.MIXED,
            reqs=[req_b, req_c],
            prefix_lens=[0, 4],
            extend_lens=[8, 1],
            req_pool_indices=torch.tensor([1, 4], dtype=torch.int64),
            ne_token_table=None,
            ne_skip_token_table_update=None,
        )

        with patch(
            "sglang.srt.model_executor.model_runner_components.ngram_embedding_manager.update_token_table",
            side_effect=_apply_update,
        ):
            _seed_stale_slot(manager, slot=1)
            manager.prepare_for_forward(batch_c, chunked_req=None)
            manager.prepare_for_forward(batch_mixed, chunked_req=None)

        self.assertIs(batch_mixed.ne_token_table, manager.table)
        self.assertEqual(manager.table[1, 0:8].tolist(), list(range(8801, 8809)))
        self.assertEqual(manager.table[4, 2:5].tolist(), [23, 24, 25])

    def test_prebuilt_slot_reuse_overwrites_stale_tokens(self):
        manager = NgramEmbeddingManager(
            enabled=True,
            table=torch.full((4, 32), -1, dtype=torch.int32),
            n=3,
        )
        req_b = _make_req(range(8801, 8809), [8809], slot=1)
        batch_prebuilt = SimpleNamespace(
            forward_mode=ForwardMode.PREBUILT,
            reqs=[req_b],
            req_pool_indices=torch.tensor([1], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([8], dtype=torch.int64),
            ne_token_table=None,
        )

        with patch(
            "sglang.srt.model_executor.model_runner_components.ngram_embedding_manager.update_token_table",
            side_effect=_apply_update,
        ):
            _seed_stale_slot(manager, slot=1)
            manager.prepare_for_forward(batch_prebuilt, chunked_req=None)

        self.assertIs(batch_prebuilt.ne_token_table, manager.table)
        self.assertEqual(manager.table[1, 6:9].tolist(), [8807, 8808, 8809])

    def test_prebuilt_short_sequence_overwrites_from_col_zero(self):
        manager = NgramEmbeddingManager(
            enabled=True,
            table=torch.full((4, 32), -1, dtype=torch.int32),
            n=3,
        )
        req_b = _make_req([101], [102], slot=2)
        batch_prebuilt = SimpleNamespace(
            forward_mode=ForwardMode.PREBUILT,
            reqs=[req_b],
            req_pool_indices=torch.tensor([2], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([1], dtype=torch.int64),
            ne_token_table=None,
        )

        with patch(
            "sglang.srt.model_executor.model_runner_components.ngram_embedding_manager.update_token_table",
            side_effect=_apply_update,
        ):
            _seed_stale_slot(manager, slot=2)
            manager.prepare_for_forward(batch_prebuilt, chunked_req=None)

        self.assertEqual(manager.table[2, 0:2].tolist(), [101, 102])


if __name__ == "__main__":
    unittest.main()
