"""Unit tests for NPU zero-sync Triton QSA graph_metadata replay (#55404)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestNpuQsaGraphMetadata(unittest.TestCase):
    def test_supports_graph_metadata_kernels_accepts_npu_qsa_pool(self):
        from sglang.srt.layers.attention.qsa import graph_metadata as gm
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        fake_pool = object.__new__(QSATokenToKVPool)
        self.assertTrue(gm.supports_graph_metadata_kernels(fake_pool, "npu"))
        self.assertTrue(gm.supports_graph_metadata_kernels(fake_pool, "cuda"))
        self.assertFalse(gm.supports_graph_metadata_kernels(fake_pool, "cpu"))
        self.assertFalse(gm.supports_graph_metadata_kernels(object(), "npu"))

    def test_launch_graph_metadata_omits_num_warps_on_npu(self):
        from sglang.srt.layers.attention.qsa import graph_metadata as gm

        fake_seq = MagicMock()
        fake_seq.device = torch.device("npu:0")
        page_table = MagicMock()
        page_table.shape = (4, 16)
        indexer = SimpleNamespace(
            graph_compressed_page_table=page_table,
            graph_compressed_lengths=MagicMock(),
            graph_prefix_lengths=MagicMock(),
            graph_write_locs=MagicMock(),
            decode_logical_positions=MagicMock(),
            pending_ring_slots=MagicMock(),
            graph_ring_group_locs=MagicMock(),
            compress_ratio=4,
        )
        meta = SimpleNamespace(
            indexer_metadata=indexer,
            sequence_lengths=MagicMock(),
            row_req_pool_indices=MagicMock(),
        )
        pool = SimpleNamespace(qsa_compressed_page_size=16)
        req_to_token = MagicMock()
        req_to_token.stride.return_value = 64

        layout_calls = []
        row_calls = []

        def _make_launcher(bucket):
            class _Kernel:
                def __getitem__(self, grid):
                    def _call(*args, **kwargs):
                        bucket.append((grid, kwargs))

                    return _call

            return _Kernel()

        with (
            patch.object(gm, "_qsa_graph_layout_kernel", _make_launcher(layout_calls)),
            patch.object(
                gm, "_qsa_graph_row_metadata_kernel", _make_launcher(row_calls)
            ),
        ):
            gm.launch_graph_metadata(
                mode=2,
                bs=4,
                num_rows=4,
                seq_lens=fake_seq,
                req_pool_indices=MagicMock(),
                extend_lens=MagicMock(),
                extend_len=1,
                num_padding=0,
                metadata=meta,
                req_to_token=req_to_token,
                pool=pool,
            )

        self.assertEqual(len(layout_calls), 1)
        self.assertEqual(len(row_calls), 1)
        self.assertNotIn("num_warps", layout_calls[0][1])
        self.assertNotIn("num_warps", row_calls[0][1])

        # CUDA path retains num_warps=1.
        fake_seq.device = torch.device("cuda:0")
        layout_calls.clear()
        row_calls.clear()
        with (
            patch.object(gm, "_qsa_graph_layout_kernel", _make_launcher(layout_calls)),
            patch.object(
                gm, "_qsa_graph_row_metadata_kernel", _make_launcher(row_calls)
            ),
        ):
            gm.launch_graph_metadata(
                mode=0,
                bs=4,
                num_rows=4,
                seq_lens=fake_seq,
                req_pool_indices=MagicMock(),
                extend_lens=None,
                extend_len=1,
                num_padding=0,
                metadata=meta,
                req_to_token=req_to_token,
                pool=pool,
            )
        self.assertEqual(row_calls[0][1].get("num_warps"), 1)

    def test_can_replay_with_gpu_kernels_allows_npu(self):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        backend = qsa_mod.QwenSparseAttnBackend.__new__(qsa_mod.QwenSparseAttnBackend)
        backend.req_to_token = MagicMock()
        meta = SimpleNamespace(
            indexer_metadata=SimpleNamespace(
                token_to_kv_pool=object.__new__(QSATokenToKVPool)
            )
        )
        fake_seq = MagicMock()
        fake_seq.is_cuda = False
        fake_seq.device = torch.device("npu:0")
        self.assertTrue(backend._can_replay_with_gpu_kernels(meta, fake_seq))


if __name__ == "__main__":
    unittest.main()
