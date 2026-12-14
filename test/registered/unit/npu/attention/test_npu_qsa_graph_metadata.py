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
        fake_seq.device = SimpleNamespace(type="npu", index=0)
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
        fake_seq.device = SimpleNamespace(type="npu", index=0)
        self.assertTrue(backend._can_replay_with_gpu_kernels(meta, fake_seq))

    def test_qsa_dense_fia_graph_variants_select(self):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod

        v_dec = qsa_mod.QsaDenseFiaGraphVariants(dense_limit=2048, extra_tokens=0)
        v_ver = qsa_mod.QsaDenseFiaGraphVariants(dense_limit=2048, extra_tokens=3)

        # Active slice <= 2048 selects dense FIA even if trailing padding slot > 2048.
        fb_dense = SimpleNamespace(
            seq_lens_cpu=torch.tensor([512, 2048, 4096], dtype=torch.int32),
            batch_size=2,
        )
        self.assertEqual(v_dec.select(fb_dense), qsa_mod.QSA_DENSE_FIA)

        fb_sparse = SimpleNamespace(
            seq_lens_cpu=torch.tensor([512, 2049], dtype=torch.int32),
            batch_size=2,
        )
        self.assertEqual(v_dec.select(fb_sparse), qsa_mod.QSA_SPARSE)

        # Target-verify extra_tokens boundary: 2045 + 3 == 2048 (dense), 2046 + 3 > 2048 (sparse).
        fb_ver_edge = SimpleNamespace(
            seq_lens_cpu=torch.tensor([100, 2045], dtype=torch.int32),
            batch_size=2,
        )
        self.assertEqual(v_ver.select(fb_ver_edge), qsa_mod.QSA_DENSE_FIA)
        fb_ver_over = SimpleNamespace(
            seq_lens_cpu=torch.tensor([100, 2046], dtype=torch.int32),
            batch_size=2,
        )
        self.assertEqual(v_ver.select(fb_ver_over), qsa_mod.QSA_SPARSE)

        # Missing seq_lens_cpu conservatively picks sparse.
        self.assertEqual(
            v_dec.select(SimpleNamespace(batch_size=1)), qsa_mod.QSA_SPARSE
        )

    def test_qsa_mtp_shared_sparse_indices_hole_free_lookup(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QSAMTPSharedSparseIndices,
        )

        state = QSAMTPSharedSparseIndices(
            layer_ids=[0],
            num_requests=4,
            token_topk=8,
            tail_width=3,
            device=torch.device("cpu"),
        )
        # Tail columns must default to -1 (no stale 0s).
        self.assertTrue((state.indices[..., 8:] == -1).all())

        # Row 0: short dense prefix captured_len=4 (< token_topk=8)
        state.indices[0, 0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        state.indices[0, 0, 4:8] = -1
        state.captured_len[0, 0] = 4

        # Row 1: full sparse captured_len=20 (>= token_topk=8)
        state.indices[0, 1, :8] = torch.tensor(
            [0, 2, 5, 7, 11, 13, 17, 19], dtype=torch.int32
        )
        state.captured_len[0, 1] = 20

        req_ids = torch.tensor([0, 1], dtype=torch.int32)
        cur_pos = torch.tensor([5, 21], dtype=torch.int32)
        out = state.lookup(req_ids, cur_pos, 0)

        # Row 0: hole-free [0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1]
        self.assertEqual(out[0, :6].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertTrue((out[0, 6:] == -1).all())
        # Row 1: sparse prefix [0..19] + tail [20, 21, -1] starting at col 8
        self.assertEqual(out[1, :8].tolist(), [0, 2, 5, 7, 11, 13, 17, 19])
        self.assertEqual(out[1, 8:].tolist(), [20, 21, -1])

    def test_supports_fused_kv_pool_accepts_npu_mha_pool(self):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        class NPUMHATokenToKVPool(MHATokenToKVPool):
            is_quantized_kv_cache = False

        pool = object.__new__(NPUMHATokenToKVPool)
        pool.is_modelslim_mxfp8 = False
        pool.dtype = torch.bfloat16

        with patch.object(qsa_mod, "_is_npu", True):
            self.assertTrue(qsa_mod.QwenSparseAttnBackend._supports_fused_kv_pool(pool))

            pool.is_modelslim_mxfp8 = True
            self.assertFalse(
                qsa_mod.QwenSparseAttnBackend._supports_fused_kv_pool(pool)
            )

            pool.is_modelslim_mxfp8 = False
            pool.dtype = torch.float32
            self.assertFalse(
                qsa_mod.QwenSparseAttnBackend._supports_fused_kv_pool(pool)
            )

    def test_npu_cudagraph_qsa_dense_fia_update_lengths_and_draft_payload(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = object.__new__(NPUCudaGraphBackend)
        backend._decode_runner = SimpleNamespace(
            raw_bs=2, bs=4, captured_req_width=3, speculative_num_steps=3
        )
        backend.get_update_attr_name = lambda: "actual_seq_lengths_kv"

        fb_ver = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens_cpu=torch.tensor([10, 20, 99, 99], dtype=torch.int32),
            seq_lens=torch.tensor([10, 20, 99, 99], dtype=torch.int32),
        )
        self.assertEqual(
            backend._qsa_dense_fia_update_lengths(fb_ver),
            [11, 12, 13, 21, 22, 23, 0, 0, 0, 0, 0, 0],
        )

        # Fallback when seq_lens_cpu is None still builds exact per-step draft payload.
        fb_draft = SimpleNamespace(
            seq_lens_cpu=None,
            seq_lens=torch.tensor([5, 12, 0, 0], dtype=torch.int32),
        )
        self.assertEqual(
            backend._build_eagle_draft_update_payload(fb_draft),
            [
                {"actual_seq_lengths_kv": [6, 13, 0, 0]},
                {"actual_seq_lengths_kv": [7, 14, 0, 0]},
            ],
        )

    def test_launch_draft_graph_metadata_triton_32_fallback(self):
        from sglang.srt.layers.attention.qsa import graph_metadata as gm

        fake_seq = MagicMock()
        fake_seq.device = SimpleNamespace(type="npu", index=0)
        req_to_token = MagicMock()
        bufs = [tuple(MagicMock() for _ in range(9)) for _ in range(2)]
        args = (bufs, req_to_token, 64, 16, 4, 64)

        row_calls = []

        class _Kernel:
            def __getitem__(self, grid):
                def _call(*a, **kw):
                    row_calls.append((grid, kw))

                return _call

        with (
            patch.object(gm.triton, "__version__", "3.2.0"),
            patch.object(gm, "_qsa_graph_row_metadata_kernel", _Kernel()),
        ):
            gm.launch_draft_graph_metadata(
                args, fake_seq, MagicMock(), bs=4, num_padding=1
            )

        self.assertEqual(len(row_calls), 2)
        self.assertEqual([c[1]["seq_offset"] for c in row_calls], [1, 2])
        self.assertEqual([c[1]["num_padding"] for c in row_calls], [1, 1])
        self.assertNotIn("num_warps", row_calls[0][1])

    def test_launch_draft_graph_metadata_triton_36_fused_npu(self):
        from sglang.srt.layers.attention.qsa import graph_metadata as gm

        fake_seq = MagicMock()
        fake_seq.device = SimpleNamespace(type="npu", index=0)
        req_to_token = MagicMock()
        bufs = tuple(tuple(MagicMock() for _ in range(9)) for _ in range(3))
        args = (bufs, req_to_token, 64, 16, 4, 64)

        fused_calls = []

        class _Kernel:
            def __getitem__(self, grid):
                def _call(*a, **kw):
                    fused_calls.append((grid, a, kw))

                return _call

        with (
            patch.object(gm.triton, "__version__", "3.6.0"),
            patch.object(gm, "_qsa_draft_graph_metadata_kernel", _Kernel()),
        ):
            gm.launch_draft_graph_metadata(
                args, fake_seq, MagicMock(), bs=4, num_padding=10
            )

        self.assertEqual(len(fused_calls), 1)
        grid, call_args, call_kwargs = fused_calls[0]
        self.assertEqual(grid, (4, 1, 3))
        # num_padding is clamped to bs=4 (arg index 6).
        self.assertEqual(call_args[6], 4)
        self.assertNotIn("num_warps", call_kwargs)

    def test_multistep_draft_out_graph_routes_npu_to_fused_launcher(self):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod
        from sglang.srt.layers.attention.qsa import graph_metadata as gm
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
        from sglang.srt.model_executor.forward_mode import ForwardMode

        bs = 4
        shared_req_to_token = MagicMock()
        shared_req_to_token.stride.return_value = 64
        shared_pool = object.__new__(QSATokenToKVPool)
        shared_pool.qsa_compress_ratio = 4
        shared_pool.qsa_compressed_page_size = 16

        def _make_step_backend(req_to_token):
            backend = qsa_mod.QwenSparseAttnBackend.__new__(
                qsa_mod.QwenSparseAttnBackend
            )
            backend.req_to_token = req_to_token
            backend.forward_metadata = None
            page_table = MagicMock()
            page_table.shape = (bs, 16)
            seq_buf = MagicMock()
            seq_buf.numel.return_value = bs
            indexer = SimpleNamespace(
                token_to_kv_pool=shared_pool,
                graph_compressed_lengths=MagicMock(),
                graph_write_locs=MagicMock(),
                graph_compressed_page_table=page_table,
                decode_logical_positions=MagicMock(),
                pending_ring_slots=MagicMock(),
                graph_ring_group_locs=MagicMock(),
                graph_prefix_lengths=MagicMock(),
            )
            meta = SimpleNamespace(
                sequence_lengths=seq_buf,
                row_req_pool_indices=MagicMock(),
                indexer_metadata=indexer,
            )
            backend._cuda_graph_metadata = {(ForwardMode.DECODE, bs): meta}
            backend._replay_cuda_graph_metadata = MagicMock()
            backend._replay_cuda_graph_metadata_gpu = MagicMock()
            return backend, meta

        b0, m0 = _make_step_backend(shared_req_to_token)
        b1, m1 = _make_step_backend(shared_req_to_token)
        draft_backend = qsa_mod.QwenSparseMultiStepDraftBackend.__new__(
            qsa_mod.QwenSparseMultiStepDraftBackend
        )
        draft_backend.attn_backends = [b0, b1]
        draft_backend._draft_graph_metadata_args = {}
        draft_backend._make_step_forward_batch = MagicMock()

        fake_seq = MagicMock()
        fake_seq.is_cuda = False
        fake_seq.device = SimpleNamespace(type="npu", index=0)
        fb = SimpleNamespace(
            batch_size=bs,
            seq_lens=fake_seq,
            seq_lens_cpu=None,
            req_pool_indices=MagicMock(),
            spec_info=None,
            num_padding=1,
        )

        with (
            patch.object(
                gm,
                "prepare_draft_graph_metadata",
                wraps=gm.prepare_draft_graph_metadata,
            ) as mock_prepare,
            patch.object(gm, "launch_draft_graph_metadata") as mock_launch,
        ):
            draft_backend.init_forward_metadata_out_graph(fb, in_capture=False)
            draft_backend.init_forward_metadata_out_graph(fb, in_capture=False)

        # Prepared once and cached for bs, launched twice via fused draft launcher.
        mock_prepare.assert_called_once()
        self.assertEqual(mock_launch.call_count, 2)
        launch_args = mock_launch.call_args.args
        self.assertIs(launch_args[1], fake_seq)
        self.assertIs(launch_args[2], fb.req_pool_indices)
        self.assertEqual(launch_args[3], bs)
        self.assertEqual(launch_args[4], 1)
        self.assertIs(b0.forward_metadata, m0)
        self.assertIs(b1.forward_metadata, m1)
        draft_backend._make_step_forward_batch.assert_not_called()
        b0._replay_cuda_graph_metadata.assert_not_called()
        b1._replay_cuda_graph_metadata.assert_not_called()
        b0._replay_cuda_graph_metadata_gpu.assert_not_called()
        b1._replay_cuda_graph_metadata_gpu.assert_not_called()

        # When step backends cannot share fused args (distinct req_to_token),
        # NPU tensors still route to direct per-step GPU replay without host fallback.
        b1.req_to_token = MagicMock()
        draft_backend._draft_graph_metadata_args.clear()
        b0.forward_metadata = None
        b1.forward_metadata = None
        with patch.object(gm, "launch_draft_graph_metadata") as mock_launch_fallback:
            draft_backend.init_forward_metadata_out_graph(fb, in_capture=False)

        mock_launch_fallback.assert_not_called()
        b0._replay_cuda_graph_metadata_gpu.assert_called_once()
        b1._replay_cuda_graph_metadata_gpu.assert_called_once()
        self.assertEqual(
            b0._replay_cuda_graph_metadata_gpu.call_args.kwargs["seq_offset"], 1
        )
        self.assertEqual(
            b1._replay_cuda_graph_metadata_gpu.call_args.kwargs["seq_offset"], 2
        )
        self.assertIs(b0.forward_metadata, m0)
        self.assertIs(b1.forward_metadata, m1)
        draft_backend._make_step_forward_batch.assert_not_called()
        b0._replay_cuda_graph_metadata.assert_not_called()
        b1._replay_cuda_graph_metadata.assert_not_called()


if __name__ == "__main__":
    unittest.main()
