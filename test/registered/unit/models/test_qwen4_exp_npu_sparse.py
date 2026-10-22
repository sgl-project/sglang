"""NPU QSA prefill and graph mapping checks on CPU."""

import unittest
from types import SimpleNamespace as NS

import torch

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
