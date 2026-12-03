"""Request-local selections and candidates survive a physical allocation change."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models.deepseek_v4_vpp_state import (
    _export_candidates,
    _install_candidates,
    export_state,
    full_page_ids,
    install_state,
    logical_selection,
    physical_selection,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestVPPState(CustomTestCase):
    def setUp(self):
        self.producer = torch.tensor(
            [[8, 9, 10, 11, 4, 5, 6, 7], [20, 21, 22, 23, 12, 13, 14, 15]]
        )
        self.consumer = torch.tensor(
            [[0, 1, 2, 3, 24, 25, 26, 27], [16, 17, 18, 19, 28, 29, 30, 31]]
        )
        self.batch = SimpleNamespace(
            req_pool_indices=torch.tensor([1, 0]),
            seq_lens=torch.tensor([8, 6]),
            seq_lens_cpu=[8, 6],
            extend_seq_lens=torch.tensor([3, 2]),
            input_ids=torch.zeros(5, dtype=torch.int64),
        )

    def test_selection_roundtrip_with_unsorted_pages_and_partial_last_page(self):
        """Sorting physical pages must retain request order and -1 sentinels."""
        for ratio in (1, 2):
            for tail_lens in (None, torch.tensor([2, 1])):
                rows = 5 if tail_lens is None else 3
                positions = torch.tensor([[0, 2, -1]] * rows, dtype=torch.int32)
                with self.subTest(ratio=ratio, rows=rows):
                    slots = physical_selection(
                        positions, self.batch, self.producer, ratio, tail_lens
                    )
                    raw = logical_selection(
                        slots, self.batch, self.producer, 4, ratio, tail_lens
                    )
                    torch.testing.assert_close(raw, positions)
                    received = physical_selection(
                        raw, self.batch, self.consumer, ratio, tail_lens
                    )
                    # Independent slot oracle: two rows/request in the tail,
                    # three in the full extend; request order is [1, 0].
                    first_rows = 3 if tail_lens is None else 2
                    expected = torch.tensor(
                        [[16, 18, -1] if ratio == 1 else [8, 14, -1]] * first_rows
                        + [[0, 2, -1] if ratio == 1 else [0, 12, -1]]
                        * (rows - first_rows),
                        dtype=torch.int32,
                    )
                    torch.testing.assert_close(received, expected)
                    self.assertFalse(torch.equal(slots, received))
        self.assertEqual(
            full_page_ids(self.batch, self.producer, 4).tolist(), [5, 3, 2, 1]
        )

    def test_export_install_keeps_full_pages_and_compact_topk_lengths(self):
        """Tail compaction changes query rows, never the source page coverage."""
        tail_lens = torch.tensor([2, 1])
        tail = SimpleNamespace(extend_seq_lens=tail_lens)
        positions = torch.tensor([[0, 2, -1]] * 3, dtype=torch.int32)
        lengths = torch.tensor([2, 1, 2], dtype=torch.int32)
        for ratio in (1, 2):
            for raw_available in (False, True):
                with self.subTest(ratio=ratio, raw_available=raw_available):
                    slots = physical_selection(
                        positions, self.batch, self.producer, ratio, tail_lens
                    )
                    core = SimpleNamespace(
                        sparse_raw_indices=lambda r: (
                            positions if raw_available else None
                        ),
                        sparse_page_indices=lambda r: slots,
                        sparse_topk_lengths=lambda r: lengths,
                    )
                    data = {
                        name: torch.arange(12).reshape(4, 3)
                        for name in ("kv", "index", "index_scale")
                    }
                    sender = SimpleNamespace(
                        page_size=4, export_source_pages=Mock(return_value=data)
                    )
                    receiver = SimpleNamespace(page_size=4, install_source_pages=Mock())
                    metadata = SimpleNamespace(
                        late_layer_tail=tail,
                        core_metadata=core,
                        candidate_metadata=None,
                    )
                    config = SimpleNamespace(
                        compress_ratios=[ratio] * 4,
                        kv_source_layer_ids=[0],
                        index_source_layer_ids=[0],
                        candidate_source_layer_id=-1,
                    )
                    payload = {"vpp_late_layer_tail": True}
                    export_state(
                        payload,
                        config=config,
                        next_layer=2,
                        batch=self.batch,
                        pool=sender,
                        req_to_token=self.producer,
                        metadata=metadata,
                    )
                    torch.testing.assert_close(
                        payload["vpp_index_positions"], positions
                    )
                    self.assertIs(payload["vpp_index_lengths"], lengths)
                    self.assertEqual(
                        sender.export_source_pages.call_args.args[1].tolist(),
                        [5, 3, 2, 1],
                    )
                    restored = SimpleNamespace(
                        late_layer_tail=tail,
                        core_metadata=SimpleNamespace(set_sparse_topk=Mock()),
                    )
                    install_state(
                        payload,
                        batch=self.batch,
                        pool=receiver,
                        req_to_token=self.consumer,
                        metadata=restored,
                    )
                    self.assertEqual(
                        receiver.install_source_pages.call_args.args[1].tolist(),
                        [4, 7, 0, 6],
                    )
                    self.assertEqual(
                        set(receiver.install_source_pages.call_args.args[2]), set(data)
                    )
                    selection = restored.core_metadata.set_sparse_topk.call_args.kwargs
                    torch.testing.assert_close(
                        selection["page_indices"],
                        torch.tensor(
                            [[16, 18, -1] if ratio == 1 else [8, 14, -1]] * 2
                            + [[0, 2, -1] if ratio == 1 else [0, 12, -1]],
                            dtype=torch.int32,
                        ),
                    )
                    self.assertIs(selection["topk_lengths"], lengths)

    def test_index_source_recomputes_selection_and_kv_source_writes_own_pages(self):
        pool = SimpleNamespace(page_size=4, export_source_pages=Mock())
        payload = {}
        export_state(
            payload,
            config=SimpleNamespace(
                compress_ratios=[1, 1],
                kv_source_layer_ids=[0, 1],
                index_source_layer_ids=[1],
                candidate_source_layer_id=-1,
            ),
            next_layer=1,
            batch=self.batch,
            pool=pool,
            req_to_token=self.producer,
            metadata=SimpleNamespace(),
        )
        self.assertEqual(payload, {})
        pool.export_source_pages.assert_not_called()

    def test_empty_batch_exports_no_pages(self):
        self.batch.req_pool_indices = torch.empty(0, dtype=torch.int64)
        self.batch.seq_lens_cpu = []
        self.assertEqual(full_page_ids(self.batch, self.producer, 4).numel(), 0)

    def test_dense_candidates_preserve_block_ids_and_decode_mask(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds

        candidate = BlockIds(
            blocks=torch.tensor([[1, 3, -1]]),
            rows_per_request=None,
            decode_mask=torch.tensor([[False, True, False, True]]),
        )
        payload = {}
        _export_candidates(payload, candidate)
        payload = {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in payload.items()
        }
        candidate.blocks.zero_()
        restored = _install_candidates(payload, None, None, None)
        self.assertIsInstance(restored, BlockIds)
        self.assertEqual(restored.blocks.tolist(), [[1, 3, -1]])
        torch.testing.assert_close(restored.decode_mask, candidate.decode_mask)

    def test_sparse_candidates_join_producer_and_rebuild_local_page_table(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import (
            _SparsePrefillTable,
        )

        events = []
        candidate = _SparsePrefillTable.__new__(_SparsePrefillTable)
        candidate.blocks = torch.zeros(3, 1, dtype=torch.int32)
        candidate.valid_lens = candidate.compress_lens = torch.tensor(
            [8, 8, 6], dtype=torch.int32
        )
        candidate.request_ids = torch.tensor([0, 0, 1], dtype=torch.int32)
        candidate.rows_per_request = torch.tensor([2, 1], dtype=torch.int32)
        candidate.q_dtype = torch.uint8
        candidate.ready = object()
        payload = {}
        with patch(
            "torch.cuda.current_stream",
            return_value=SimpleNamespace(wait_event=lambda event: events.append(event)),
        ):
            _export_candidates(payload, candidate)
        self.assertEqual(events, [candidate.ready])
        with patch(
            "sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table._build_prefill_table"
        ) as build:
            _install_candidates(
                payload,
                self.batch,
                SimpleNamespace(get_index_k_page_size=lambda r: 2),
                self.consumer,
                torch.tensor([2, 1]),
            )
        self.assertEqual(
            build.call_args.kwargs["page_table"].tolist(),
            [[8, 9, 14, 15], [8, 9, 14, 15], [0, 1, 12, 13]],
        )
        self.assertIs(build.call_args.kwargs["valid_lens"], candidate.valid_lens)
        self.assertNotIn("vpp_candidate_phys_blocks", payload)


if __name__ == "__main__":
    unittest.main()
