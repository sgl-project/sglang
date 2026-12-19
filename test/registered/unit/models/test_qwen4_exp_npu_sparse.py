"""NPU QSA prefill and graph mapping checks on CPU."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.srt.layers.attention.qsa import metadata as qsa_metadata
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class CudaAliasedCPUTensor(torch.Tensor):
    """Exercise non-CUDA tensor math with transfer_to_npu's CUDA alias."""

    @property
    def is_cuda(self):
        return True


class NPUTaggedCPUTensor(CudaAliasedCPUTensor):
    """Run integer math on CPU while exercising the NPU dispatch predicate."""

    @property
    def device(self):
        return NS(type="npu")


class NoAdvancedIndexTable(NPUTaggedCPUTensor):
    """Reject the expensive two-dimensional NPU advanced-indexing route."""

    def __getitem__(self, key):
        if isinstance(key, tuple) and all(isinstance(x, torch.Tensor) for x in key):
            raise AssertionError(
                "prefill lookup used two-dimensional advanced indexing"
            )
        return super().__getitem__(key)


class NoFlatViewTable(NPUTaggedCPUTensor):
    """Keep unoptimized lookup modes on their existing table-indexing path."""

    def view(self, *shape):
        raise AssertionError("fallback lookup flattened the slot table")


class TestNPUPrefillMapping(CustomTestCase):
    @staticmethod
    def inputs(rows=32, npu=True):
        # A contiguous subview with a nonzero storage offset. Physical slot IDs
        # deliberately differ from table offsets, and request 1 has no valid KV.
        table = torch.tensor(
            [
                [-9] * 5,
                [11, 17, 23, 29, 31],
                [41, 43, 47, 53, 59],
                [61, 67, 71, 73, 79],
            ],
            dtype=torch.int32,
        )[1:]
        sequence_ids = torch.tensor([2, 0, 1]).repeat((rows + 2) // 3)[:rows]
        indices = torch.tensor([-1, 0, 2, 4, 5, 8], dtype=torch.int32).repeat(rows, 1)
        if npu:
            indices = indices.as_subclass(NPUTaggedCPUTensor)
        metadata = NS(
            sequence_lengths=torch.tensor([3, 0, 5]),
            token_to_batch_idx=sequence_ids,
            token_slot_table=table,
            is_cuda_graph=False,
        )
        expected = torch.tensor(
            [[-1, 61, 71, 79, -1, -1], [-1, 11, 23, -1, -1, -1], [-1] * 6],
            dtype=torch.int32,
        ).repeat((rows + 2) // 3, 1)[:rows]
        return indices, metadata, expected

    @patch.object(backend, "_is_npu", True)
    @patch.object(
        backend, "_npu_sparse_attention", new=lambda q, k, v, slots, scale: slots
    )
    def test_forward_extend_avoids_aicpu_lookup_and_preserves_slots(self):
        indices, metadata, expected = self.inputs()
        metadata.token_slot_table = metadata.token_slot_table.as_subclass(
            NoAdvancedIndexTable
        )
        owner = QwenSparseAttnBackend()
        owner.qsa_profile = None
        owner.forward_metadata = metadata
        owner.token_to_kv_pool = NS(
            layer_router=NS(read=lambda layer: NS(key=lambda: None, value=lambda: None))
        )
        q = torch.zeros((32, 1, 1)).as_subclass(NPUTaggedCPUTensor)
        actual = owner.forward_extend(
            q,
            None,
            None,
            NS(layer_id=0, tp_q_head_num=1, head_dim=1, scaling=1.0),
            NS(forward_mode=None),
            save_kv_cache=False,
            topk_indices=indices,
        )
        torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)

    def test_prefill_mapping_tracks_updated_slots_and_bounds(self):
        indices, metadata, _ = self.inputs()
        table = metadata.token_slot_table.as_subclass(NoAdvancedIndexTable)
        self.assertGreater(table.storage_offset(), 0)
        metadata.token_slot_table = table
        metadata.sequence_lengths.copy_(torch.tensor([1, 5, 3]))
        metadata.token_to_batch_idx.copy_(torch.arange(32) % 3)
        table.add_(100)
        expected = torch.tensor(
            [
                [-1, 111, -1, -1, -1, -1],
                [-1, 141, 147, 159, -1, -1],
                [-1, 161, 171, -1, -1, -1],
            ],
            dtype=torch.int32,
        ).repeat(11, 1)[:32]
        actual = QwenSparseAttnBackend._logical_to_physical(
            indices, metadata, is_prefill=True
        )
        torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)

    def test_mapping_fallbacks_preserve_values(self):
        for mode in ("cpu", "small", "empty", "strided", "decode", "graph"):
            with self.subTest(mode=mode):
                rows = 31 if mode == "small" else 0 if mode == "empty" else 32
                indices, metadata, expected = self.inputs(rows, npu=mode != "cpu")
                table = metadata.token_slot_table
                if mode == "strided":
                    table = torch.empty((5, 3), dtype=table.dtype).t().copy_(table)
                table = table.as_subclass(NoFlatViewTable)
                metadata.token_slot_table = table
                if mode == "graph":
                    metadata.is_cuda_graph = True
                    metadata.req_to_token = table
                    metadata.row_req_pool_indices = torch.tensor([0, 1, 2])
                    metadata.token_slot_table = torch.zeros_like(table)
                kwargs = {} if mode == "decode" else {"is_prefill": True}
                actual = QwenSparseAttnBackend._logical_to_physical(
                    indices, metadata, **kwargs
                )
                torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)

    def test_prefill_uses_tp_row_slice(self):
        indices, metadata, expected = self.inputs(rows=39)
        metadata.token_slot_table = metadata.token_slot_table.as_subclass(
            NoAdvancedIndexTable
        )
        rows = slice(7, 39)
        actual = QwenSparseAttnBackend._logical_to_physical(
            indices[rows], metadata, rows, is_prefill=True
        )
        torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected[rows])


class TestNPUQSADispatch(CustomTestCase):
    def test_prefill_key_gather_preserves_request_order_without_cuda_kernel(self):
        buffer = torch.arange(4 * 128).reshape(4, 1, 128)
        buffer = buffer.as_subclass(CudaAliasedCPUTensor)
        owner = NS(
            token_to_kv_pool=NS(get_qsa_compressed_k_buffer=lambda layer: buffer),
            compress_ratio=4,
            sequence_lengths=torch.tensor([8, 2, 4]),
            prefill_sequence_lengths_cpu=(8, 2, 4),
            token_to_batch_idx=torch.tensor([0, 0, 1, 2]),
            token_slot_table=torch.tensor(
                [[12, 13, 14, 15, 4, 5, 6, 7], list(range(8)), list(range(8, 16))]
            ),
        )
        keys, starts, ends, lengths = (
            qsa_metadata.QSAIndexerMetadata.get_prefill_mqa_inputs(
                owner, 0, torch.tensor([3, 7, 1, 3])
            )
        )
        torch.testing.assert_close(keys, buffer[[3, 1, 2]])
        self.assertEqual(starts.tolist(), [0, 0, 2, 2])
        self.assertEqual(ends.tolist(), [1, 2, 2, 3])
        self.assertEqual(lengths.tolist(), [8, 2, 4])
        owner.sequence_lengths = torch.tensor([0, 0, 0])
        owner.prefill_sequence_lengths_cpu = (0, 0, 0)
        owner.token_to_batch_idx = torch.empty(0, dtype=torch.long)
        keys, starts, ends, _ = qsa_metadata.QSAIndexerMetadata.get_prefill_mqa_inputs(
            owner, 0, torch.empty(0, dtype=torch.long)
        )
        self.assertEqual(keys.shape, (0, 1, 128))
        self.assertEqual(starts.numel(), 0)
        self.assertEqual(ends.numel(), 0)

    def test_graph_mapping_reads_live_request_ids_and_slots(self):
        metadata = NS(
            sequence_lengths=torch.tensor([3, 2]),
            token_to_batch_idx=torch.tensor([0, 1]),
            token_slot_table=torch.zeros((2, 1), dtype=torch.int32),
            is_cuda_graph=True,
            row_req_pool_indices=torch.tensor([2, 0]),
            req_to_token=torch.tensor(
                [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]]
            ),
        )
        indices = torch.tensor([[0, 2, -1], [1, 2, -1]])
        actual = QwenSparseAttnBackend._logical_to_physical(indices, metadata)
        torch.testing.assert_close(
            actual, torch.tensor([[30, 32, -1], [11, -1, -1]], dtype=torch.int32)
        )
        metadata.row_req_pool_indices.copy_(torch.tensor([1, 2]))
        metadata.req_to_token[1, 2] = 99
        actual = QwenSparseAttnBackend._logical_to_physical(indices, metadata)
        torch.testing.assert_close(
            actual, torch.tensor([[20, 99, -1], [31, -1, -1]], dtype=torch.int32)
        )

    def test_eager_mapping_retains_per_batch_table(self):
        metadata = NS(
            sequence_lengths=torch.tensor([2]),
            token_to_batch_idx=torch.tensor([0]),
            token_slot_table=torch.tensor([[7, 9, 11]]),
            is_cuda_graph=False,
        )
        result = QwenSparseAttnBackend._logical_to_physical(
            torch.tensor([[1, 2, -1]]), metadata
        )
        torch.testing.assert_close(
            result, torch.tensor([[9, -1, -1]], dtype=torch.int32)
        )


if __name__ == "__main__":
    unittest.main()
