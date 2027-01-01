"""TP row sharding for the V4.1 prefill and verify indexers."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.index_logits import (
    flat_index_logits_row_alignment,
    flat_index_logits_rows_per_tile,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import DeepGEMMPrefillData
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class IndexerInputSink:
    """Stop at the GPU backend boundary, retaining the actual dispatch inputs."""

    def topk_prefill(self, inputs):
        self.inputs = inputs

    def publish_prefill(self, inputs):
        self.inputs = inputs

    def publish_prefill_graph(self, inputs, padded_rows, table):
        self.inputs = inputs


class TestPrefillQueryView(CustomTestCase):
    def test_narrow_preserves_global_k_and_slices_all_row_operands(self):
        data = DeepGEMMPrefillData(
            k_slots=torch.arange(30),
            request_starts=torch.tensor([0] * 5 + [10] * 3),
            lens_per_request=[10, 0, 20],
            rows_per_request=[5, 0, 3],
            compress_lens=torch.arange(8),
            q_fp4=torch.arange(8 * 2 * 64).view(8, 2, 64),
            q_sf=torch.arange(16).view(8, 2),
            weights=torch.arange(16).view(8, 2).float(),
        )
        for rows, counts in ((slice(3, 7), [2, 0, 2]), (slice(8, 8), [0, 0, 0])):
            with self.subTest(rows=rows):
                local = data.narrow(rows)
                self.assertEqual(local.rows_per_request, counts)
                self.assertEqual(local.num_rows, sum(counts))
                self.assertIs(local.k_slots, data.k_slots)
                self.assertIs(local.lens_per_request, data.lens_per_request)
                for field in (
                    "request_starts",
                    "compress_lens",
                    "q_fp4",
                    "q_sf",
                    "weights",
                ):
                    original = getattr(data, field)
                    view = getattr(local, field)
                    torch.testing.assert_close(view, original[rows])
                    self.assertEqual(
                        view.untyped_storage().data_ptr(),
                        original.untyped_storage().data_ptr(),
                    )
        self.assertEqual(data.rows_per_request, [5, 0, 3])

    @patch("torch.version.cuda", None)
    def test_shard_and_budget_tiles_share_mma_alignment(self):
        # Test the host-side alignment math, not GPU-specific wave rounding.
        # A CUDA-built torch can be present in CPU CI; probing its SM count
        # would initialize CUDA in the fork worker.
        for heads in (16, 32, 64):
            alignment = flat_index_logits_row_alignment(heads)
            tile = flat_index_logits_rows_per_tile(
                1024, 4096, heads=heads, budget_bytes=4096 * 4 * 13
            )
            self.assertEqual(tile % alignment, 0)
            self.assertLessEqual(tile, 13)


class TestVerifyRowShard(CustomTestCase):
    def shard(
        self,
        rows,
        rank,
        *,
        flag=None,
        overlap=True,
        topk=1,
        tp=8,
        ratio=1,
        verify=True,
    ):
        selector = TopKSelector(DSATopKBackend.SGL_KERNEL)
        inputs = SimpleNamespace(
            req_rows=torch.empty(rows), compress_ratio=ratio, is_verify=verify
        )
        parallel = SimpleNamespace(
            attn_tp_rank=rank, attn_tp_group=None, attn_tp_size=8, tp_size=tp
        )
        flag_ctx = (
            envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(flag)
            if flag is not None
            else patch.dict("os.environ", {}, clear=False)
        )
        with (
            patch.object(
                dense_blocks,
                "get_platform",
                return_value=SimpleNamespace(is_sm120=True),
            ),
            patch.object(dense_blocks, "get_parallel", return_value=parallel),
            flag_ctx,
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_TOPK_V2_MODE.override(topk),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(overlap),
        ):
            if flag is None:
                os.environ.pop("SGLANG_OPT_DSV4_INDEXER_TP_SHARD", None)
                envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.clear()
            try:
                return dense_blocks._verify_row_shard(inputs, selector)
            finally:
                if flag is None:
                    envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.clear()

    def test_contiguous_rows_and_empty_trailing_rank(self):
        for rows, per_rank in ((42, 6), (72, 9), (102, 13), (120, 15)):
            for rank in range(8):
                with self.subTest(rows=rows, rank=rank):
                    shard = self.shard(rows, rank)
                    self.assertIsNotNone(shard)
                    self.assertEqual(shard.rows_per_rank(rows), per_rank)
                    start = min(rank * per_rank, rows)
                    self.assertEqual(
                        shard.local_rows(rows),
                        slice(start, min(rows, start + per_rank)),
                    )

    def test_replicated_fallback(self):
        for rows in (6, 24, 36, 41):
            for flag in (None, True):
                with self.subTest(rows=rows, flag=flag):
                    self.assertIsNone(self.shard(rows, 0, flag=flag))
        for kwargs in (
            dict(flag=False),
            dict(topk=0),
            dict(tp=16),
            dict(verify=False),
            dict(ratio=2),
        ):
            with self.subTest(**kwargs):
                self.assertIsNone(self.shard(72, 0, **kwargs))

    def test_empty_trailing_rank_participates_in_all_gather(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
        from sglang.srt.layers.attention.dsv4.v41_indexer.types import DecodeInputs

        rows, topk, lmax = 42, 8, 64
        gathered_inputs = []

        class Group:
            def all_gather_into_tensor(self, out, local):
                gathered_inputs.append(local.clone())
                out.fill_(-1)
                out[:rows] = torch.arange(rows * topk, dtype=torch.int32).view(
                    rows, topk
                ) % lmax

        parallel = SimpleNamespace(
            attn_tp_rank=7, attn_tp_group=Group(), attn_tp_size=8, tp_size=8
        )
        selector = TopKSelector(DSATopKBackend.SGL_KERNEL)
        req_to_token = (
            torch.arange(7 * 128, dtype=torch.int32).view(7, 128) + 1000
        )
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda _: torch.zeros(
                (4, 64 * 68), dtype=torch.uint8
            )
        )
        indexer = SimpleNamespace(
            index_topk=topk,
            queries=lambda q_lora, freqs: torch.zeros((rows, 32, 128)),
            head_weights=lambda x: torch.zeros((rows, 32)),
        )
        with patch.object(
            dense_blocks,
            "get_platform",
            return_value=SimpleNamespace(is_sm90=False, is_sm120=True),
        ), patch.object(
            dense_blocks.torch.cuda, "is_available", return_value=False
        ), patch.object(
            scoring,
            "get_platform",
            return_value=SimpleNamespace(is_sm90=False, is_sm120=True),
        ), patch.object(
            dense_blocks, "get_parallel", return_value=parallel
        ), patch.object(
            scoring,
            "flat_selection_slots",
            side_effect=lambda raw, starts, flat, out: out[: raw.shape[0]].copy_(
                flat[starts[:, None] + raw.long()]
            ),
        ):
            backend = dense_blocks.DenseBlocksBackend(
                token_to_kv_pool=pool,
                req_to_token=req_to_token,
                candidate_topk_blocks=16,
                candidate_block_size=8,
                use_deep_gemm_publish=False,
                use_deep_gemm_consume=False,
                selector=selector,
            )
            out_pub = torch.full((rows, topk), -9, dtype=torch.int32)
            out_con = torch.full((rows, topk), -9, dtype=torch.int32)
            base_kwargs = dict(
                indexer=indexer,
                compress_ratio=1,
                freqs_cis=torch.ones((128, 64), dtype=torch.complex64),
                x=torch.zeros((rows, 1)),
                q_lora=torch.zeros((rows, 1)),
                positions=torch.full((rows,), 31, dtype=torch.int32),
                req_rows=torch.arange(7, dtype=torch.int32).repeat_interleave(6),
                paged_metadata=SimpleNamespace(
                    max_compressed_seq_len=lmax, rows_per_request=6
                ),
                is_verify=True,
            )
            published = backend.publish_decode(
                DecodeInputs(layer_id=0, out_page_indices=out_pub, **base_kwargs)
            )
            self.assertEqual(published.blocks.shape, (0, 8))
            backend.consume_decode(
                DecodeInputs(layer_id=1, out_page_indices=out_con, **base_kwargs),
                published,
            )
        self.assertEqual(len(gathered_inputs), 2)
        for local in gathered_inputs:
            self.assertEqual(local.shape, (6, topk))
            self.assertTrue(torch.all(local == -1).item())
        self.assertTrue(torch.equal(out_pub, out_con))
        self.assertTrue(torch.all(out_pub >= 1000).item())


if __name__ == "__main__":
    unittest.main()
