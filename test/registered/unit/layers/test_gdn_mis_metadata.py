import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.linear.gdn_backend import build_gdn_mis_metadata
from sglang.srt.layers.pooler import pool_at_delimiter_positions
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGDNMISMetadata(CustomTestCase):
    @staticmethod
    def _batch():
        return SimpleNamespace(
            is_prefill_only=True,
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[12, 8],
            multi_item_delimiter_indices=[
                torch.tensor([3, 5, 11]),
                torch.tensor([0, 1, 7]),
            ],
            input_ids=torch.zeros(23, dtype=torch.int64),
            forward_mode=ForwardMode.EXTEND,
            tbo_parent_token_range=None,
        )

    def test_batch_tensors_follow_slot_assignment(self):
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                slots = torch.tensor([1, 3], dtype=dtype)
                first = build_gdn_mis_metadata(
                    self._batch(), cache_indices=slots
                ).batch_tensors
                slots[:] = torch.tensor([3, 1], dtype=dtype)
                second = build_gdn_mis_metadata(
                    self._batch(), cache_indices=slots
                ).batch_tensors
                for tensors, query, items in (
                    (first, [1], [1, 1, 3, 3]),
                    (second, [3], [3, 3, 1, 1]),
                ):
                    self.assertEqual(tensors.query_cache_indices.tolist(), query)
                    self.assertEqual(tensors.item_ssm_indices.tolist(), items)
                    self.assertEqual(tensors.item_conv_indices.tolist(), list(range(4)))
                    self.assertEqual(tensors.query_has_initial_states.tolist(), [False])
                    self.assertEqual(
                        tensors.item_has_initial_states.tolist(), [True] * 4
                    )
                    self.assertEqual(tensors.item_ssm_indices.dtype, dtype)
                self.assertNotEqual(
                    first.item_ssm_indices.data_ptr(),
                    second.item_ssm_indices.data_ptr(),
                )

    def test_only_candidate_tokens_are_processed(self):
        for query_len, item_lens in (
            (3, [2]),
            (0, [2, 1]),
            (2, [1, 2, 1]),
        ):
            with self.subTest(query_len=query_len, item_lens=item_lens):
                delimiters = []
                expected_segments = []
                offset = query_len
                for item_len in item_lens:
                    delimiters.append(offset)
                    expected_segments.append(
                        list(range(offset + 1, offset + 1 + item_len))
                    )
                    offset += item_len + 1
                delimiters.append(offset)
                forward_batch = SimpleNamespace(
                    input_ids=torch.empty(offset + 1, dtype=torch.int64),
                    extend_seq_lens_cpu=[offset + 1],
                    extend_prefix_lens_cpu=[0],
                    multi_item_delimiter_indices=[
                        torch.tensor(delimiters, dtype=torch.int64)
                    ],
                    is_prefill_only=True,
                )

                metadata = build_gdn_mis_metadata(forward_batch)
                boundaries = metadata.item_cu_seqlens.tolist()
                actual_segments = [
                    metadata.item_token_indices[start:end].tolist()
                    for start, end in zip(boundaries, boundaries[1:])
                ]
                self.assertEqual(actual_segments, expected_segments)

    def test_allows_trailing_attention_padding(self):
        forward_batch = SimpleNamespace(
            input_ids=torch.empty(8, dtype=torch.int64),
            extend_seq_lens_cpu=[5],
            extend_prefix_lens_cpu=[0],
            multi_item_delimiter_indices=[torch.tensor([1, 4], dtype=torch.int64)],
            is_prefill_only=True,
        )

        metadata = build_gdn_mis_metadata(forward_batch)

        torch.testing.assert_close(
            torch.cat([metadata.query_token_indices, metadata.item_token_indices])
            .sort()
            .values,
            torch.tensor([0, 2, 3], dtype=torch.int64),
        )

    def test_mixed_batch_with_empty_query(self):
        forward_batch = SimpleNamespace(
            input_ids=torch.empty(16, dtype=torch.int64),
            extend_seq_lens_cpu=[9, 7],
            extend_prefix_lens_cpu=[0, 0],
            multi_item_delimiter_indices=[
                torch.tensor([0, 3, 8], dtype=torch.int64),
                torch.tensor([4, 6], dtype=torch.int64),
            ],
            is_prefill_only=True,
        )

        metadata = build_gdn_mis_metadata(forward_batch)

        self.assertEqual(metadata.query_seq_lens_cpu, [4])
        self.assertEqual(metadata.item_seq_lens_cpu, [2, 4, 1])
        torch.testing.assert_close(
            metadata.query_token_indices,
            torch.tensor([9, 10, 11, 12], dtype=torch.int64),
        )
        torch.testing.assert_close(
            metadata.query_cu_seqlens,
            torch.tensor([0, 4], dtype=torch.int32),
        )
        torch.testing.assert_close(
            metadata.query_request_indices,
            torch.tensor([1], dtype=torch.int64),
        )
        torch.testing.assert_close(
            metadata.item_token_indices,
            torch.tensor([1, 2, 4, 5, 6, 7, 14], dtype=torch.int64),
        )
        torch.testing.assert_close(
            metadata.item_cu_seqlens,
            torch.tensor([0, 2, 6, 7], dtype=torch.int32),
        )
        torch.testing.assert_close(
            metadata.item_request_indices,
            torch.tensor([0, 0, 1], dtype=torch.int64),
        )

        packed_output = torch.zeros(16, 1)
        indices = metadata.item_token_indices
        packed_output[indices, 0] = indices.float() + 1
        pooled = pool_at_delimiter_positions(
            data=packed_output, forward_batch=forward_batch, device=torch.device("cpu")
        )
        torch.testing.assert_close(pooled[0][1:], torch.tensor([[3.0], [8.0]]))
        torch.testing.assert_close(pooled[1][1:], torch.tensor([[15.0]]))

    def test_build_gdn_mis_chunk_tables_boundaries_and_empty(self):
        from sglang.srt.layers.attention.linear.gdn_backend import (
            _build_gdn_mis_chunk_tables,
        )

        empty = _build_gdn_mis_chunk_tables([], torch.device("cpu"))
        self.assertTrue(empty.single_chunk_only)
        torch.testing.assert_close(
            empty.cu_seqlens, torch.tensor([0], dtype=torch.int32)
        )
        self.assertEqual(tuple(empty.indices.shape), (0, 2))
        torch.testing.assert_close(empty.offsets, torch.tensor([0], dtype=torch.int32))

        single = _build_gdn_mis_chunk_tables([1, 63, 64], torch.device("cpu"))
        self.assertTrue(single.single_chunk_only)
        torch.testing.assert_close(
            single.cu_seqlens, torch.tensor([0, 1, 64, 128], dtype=torch.int32)
        )
        torch.testing.assert_close(
            single.indices,
            torch.tensor([[0, 0], [1, 0], [2, 0]], dtype=torch.int32),
        )
        torch.testing.assert_close(
            single.offsets, torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        )

        multi = _build_gdn_mis_chunk_tables([64, 65, 129], torch.device("cpu"))
        self.assertFalse(multi.single_chunk_only)
        torch.testing.assert_close(
            multi.cu_seqlens, torch.tensor([0, 64, 129, 258], dtype=torch.int32)
        )
        torch.testing.assert_close(
            multi.indices,
            torch.tensor(
                [[0, 0], [1, 0], [1, 1], [2, 0], [2, 1], [2, 2]], dtype=torch.int32
            ),
        )
        torch.testing.assert_close(
            multi.offsets, torch.tensor([0, 1, 3, 6], dtype=torch.int32)
        )


if __name__ == "__main__":
    unittest.main()
