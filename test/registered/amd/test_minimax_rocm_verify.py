"""ROCm MiniMax sparse attention: verify metadata and routing."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(torch.version.hip, "ROCm verify integration")
class TestMiniMaxROCmVerify(unittest.TestCase):
    def setUp(self):
        from sglang.srt.layers.attention.minimax_sparse import (
            MiniMaxSparseAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        self.backend = MiniMaxSparseAttnBackend.__new__(MiniMaxSparseAttnBackend)
        self.backend._linear_verify = True
        self.backend.speculative_num_draft_tokens = 4
        self.backend._linear_verify_meta = None
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([127, 2047], dtype=torch.int32, device="cuda"),
            req_pool_indices=torch.tensor([3, 1], dtype=torch.int64, device="cuda"),
            out_cache_loc=torch.arange(8, dtype=torch.int64, device="cuda"),
            extend_seq_lens=None,
            extend_prefix_lens=None,
        )
        self.q = torch.zeros(8, 1, 128, dtype=torch.bfloat16, device="cuda")
        self.seen = []

        def decode(q, k, v, layer, batch, save_kv_cache, **kwargs):
            self.seen.append(batch)
            # Expose the metadata received by the unchanged sparse decoder.
            return None, torch.stack((batch.req_pool_indices, batch.seq_lens), -1)

        self.backend.forward_decode = decode

    def run_verify(self):
        self.backend._init_linear_verify_metadata(self.batch)
        return self.backend.forward_extend(
            self.q,
            self.q,
            self.q,
            None,
            self.batch,
            idx_q=self.q,
            idx_k=self.q,
            idx_v=None,
        )[1]

    def assert_causal_rows(self, output, expected):
        torch.testing.assert_close(
            output,
            torch.tensor(expected, dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )
        self.assertIsNot(self.seen[-1], self.batch)
        self.assertIs(self.seen[-1].out_cache_loc, self.batch.out_cache_loc)
        self.assertIsNone(self.batch.extend_seq_lens)
        self.assertEqual(self.batch.seq_lens.numel(), 2)

    def test_verify_keeps_original_batch_and_cache_locations(self):
        output = self.run_verify()
        self.assert_causal_rows(
            output,
            [
                [3, 128],
                [3, 129],
                [3, 130],
                [3, 131],
                [1, 2048],
                [1, 2049],
                [1, 2050],
                [1, 2051],
            ],
        )
        self.assertEqual(self.batch.seq_lens.tolist(), [127, 2047])

    def test_graph_replay_reads_new_prefixes_and_requests(self):
        self.run_verify()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self.run_verify()
        self.batch.seq_lens.copy_(
            torch.tensor([4095, 255], dtype=torch.int32, device="cuda")
        )
        self.batch.req_pool_indices.copy_(
            torch.tensor([2, 0], dtype=torch.int64, device="cuda")
        )
        graph.replay()
        self.assert_causal_rows(
            output,
            [
                [2, 4096],
                [2, 4097],
                [2, 4098],
                [2, 4099],
                [0, 256],
                [0, 257],
                [0, 258],
                [0, 259],
            ],
        )
        self.assertEqual(self.batch.seq_lens.tolist(), [4095, 255])

    def test_eager_verify_without_host_lengths_bounds_its_last_draft_row(self):
        """ROCm linear verify runs without host seq_lens, so an eager step bounds its
        KV reads without them. With a 4096-token context, a 4092-token prefix and 8
        draft rows, the last row reads 4100 keys; a 4096-key bound sizes the eager
        indexer's score buffer one block short, and it writes past the buffer."""
        from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
            MiniMaxROCmSparseAttnBackend,
        )

        class _Backend(MiniMaxROCmSparseAttnBackend):
            def __init__(self):  # no model runner, see the attributes below
                pass

        backend = _Backend()
        backend._linear_verify = True
        backend.speculative_num_draft_tokens = 8
        backend.index_cache_enabled = False
        backend._msa_owns_decode = False
        backend.max_kv_len = 4096 + 8
        self.batch.seq_lens = torch.tensor([4092], dtype=torch.int32, device="cuda")
        self.batch.seq_lens_cpu = None
        backend.init_forward_metadata_out_graph(self.batch)
        self.assertGreaterEqual(backend._max_seqlen_k, 4092 + 8)

    def test_hybrid_asks_for_host_lengths_only_through_its_backends(self):
        """The scheduler reads needs_cpu_seq_lens from the hybrid backend only: it must
        follow the sparse backend, and the dense one where its metadata is built."""
        from sglang.srt.layers.attention.minimax_sparse import (
            MiniMaxHybridAttnBackend,
        )

        def hybrid(sparse_needs, dense_needs, skips_dense):
            dense = SimpleNamespace(runner_ids=(0,), needs_cpu_seq_lens=dense_needs)
            sparse = SimpleNamespace(
                needs_cpu_seq_lens=sparse_needs,
                skips_unused_dense_metadata=lambda: skips_dense,
            )
            return MiniMaxHybridAttnBackend(dense, sparse, sparse_layer_ids=[0])

        self.assertFalse(hybrid(False, True, True).needs_cpu_seq_lens)
        self.assertTrue(hybrid(False, True, False).needs_cpu_seq_lens)
        self.assertTrue(hybrid(True, False, True).needs_cpu_seq_lens)

    def test_missing_metadata_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Missing MiniMax-M3 linear verify"):
            self.backend.forward_extend(
                self.q,
                self.q,
                self.q,
                None,
                self.batch,
                idx_q=self.q,
                idx_k=self.q,
                idx_v=None,
            )


if __name__ == "__main__":
    unittest.main()
