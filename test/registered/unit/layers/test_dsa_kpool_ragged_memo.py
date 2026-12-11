"""Layer-invariant eager memoization and CUDA-graph isolation in IndexerKPool."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa import dsa_indexer_kpool as kpool_mod
from sglang.srt.layers.attention.dsa import kpool_fp8_index as kpool_idx_mod
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _eager_get_topk_ragged():
    fn = IndexerKPool._get_topk_ragged_kpool
    return getattr(fn, "_torchdynamo_orig_callable", fn)


def _make_batch(device, seq_lens, extend_lens, req_ids, *, include_cpu_mirror=True):
    bs = len(seq_lens)
    total_q = sum(extend_lens)
    req_pool = torch.tensor(req_ids, dtype=torch.int32, device=device)
    block_tables = torch.arange(bs * 16, dtype=torch.int32, device=device).view(bs, 16)
    seq_lens_expanded = torch.repeat_interleave(
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
        torch.tensor(extend_lens, dtype=torch.int32, device=device),
    )
    batch = SimpleNamespace(
        batch_size=bs,
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens_cpu=extend_lens,
        req_pool_indices=req_pool,
        req_pool_indices_cpu=torch.tensor(req_ids, dtype=torch.int32)
        if include_cpu_mirror
        else None,
    )
    metadata = SimpleNamespace(
        attn_metadata=SimpleNamespace(page_size=64, topk_indices_offset=None),
        topk_transform_method=TopkTransformMethod.RAGGED,
        get_page_table_64=lambda: block_tables,
        get_seqlens_expanded=lambda: seq_lens_expanded,
    )
    return batch, metadata, total_q


class TestDsaKpoolRaggedMemo(CustomTestCase):
    def test_multi_layer_eager_memoizes_and_skips_req_pool_item_sync(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch, metadata, total_q = _make_batch(
            device, seq_lens=[256, 384], extend_lens=[2, 3], req_ids=[4, 7]
        )

        # Trap any per-request .item() sync on req_pool_indices.
        orig_item = torch.Tensor.item

        def _guarded_item(tensor):
            if tensor.data_ptr() == batch.req_pool_indices.data_ptr() or (
                batch.req_pool_indices.numel() > 0
                and tensor.storage().data_ptr()
                == batch.req_pool_indices.storage().data_ptr()
            ):
                raise AssertionError("req_pool_indices.item() must not be called")
            return orig_item(tensor)

        seen_tables = []

        class _FakePool:
            index_page_size = 64

            def get_index_k_scale_buffer(
                self, layer_id, seq_len_t, page_table, max_len, _len2
            ):
                seen_tables.append(
                    (
                        layer_id,
                        int(orig_item(seq_len_t.reshape(-1)[0])),
                        page_table.clone(),
                        page_table.is_contiguous(),
                    )
                )
                k = torch.zeros(
                    (max_len, 128), dtype=torch.float8_e4m3fn, device=device
                )
                s = torch.ones((max_len, 1), dtype=torch.float32, device=device)
                return k, s

        fake_pool = _FakePool()
        indexer = SimpleNamespace(
            index_kpool=4,
            index_topk=16,
            head_dim=128,
            alt_stream=None,
            _kpool_topk_by_row_chunks=lambda **kw: torch.zeros(
                (kw["q_fp8"].shape[0], 16 + 3), dtype=torch.int32, device=device
            ),
        )
        q_fp8 = torch.zeros((total_q, 8, 128), dtype=torch.float8_e4m3fn, device=device)
        weights = torch.zeros((total_q, 8), dtype=torch.float32, device=device)

        build_calls = 0
        orig_build = kpool_idx_mod.build_pooled_page_table_64

        def _counting_build(*args, **kwargs):
            nonlocal build_calls
            build_calls += 1
            return orig_build(*args, **kwargs)

        with (
            patch.object(kpool_mod, "get_token_to_kv_pool", return_value=fake_pool),
            patch.object(kpool_mod, "get_is_capture_mode", return_value=False),
            patch.object(kpool_mod, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(kpool_mod, "_should_fuse_kpool_topk", return_value=False),
            patch.object(kpool_idx_mod, "build_pooled_page_table_64", _counting_build),
            patch.object(torch.Tensor, "item", _guarded_item),
        ):
            fn = _eager_get_topk_ragged()
            for layer_id in range(4):
                out = fn(indexer, batch, layer_id, q_fp8, weights, metadata)
                self.assertEqual(tuple(out.shape), (total_q, 19))

        # 2 non-empty requests built once total across 4 layers (not 8 times).
        self.assertEqual(build_calls, 2)
        self.assertEqual(len(seen_tables), 8)
        for _, _, table, is_contig in seen_tables:
            self.assertTrue(is_contig)
            self.assertEqual(table.shape[0], 1)
        # All 4 layers share identical sliced tables.
        self.assertTrue(torch.equal(seen_tables[0][2], seen_tables[2][2]))
        self.assertTrue(torch.equal(seen_tables[1][2], seen_tables[3][2]))

    def test_cuda_graph_capture_and_breakable_bypass_memo(self):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        batch, metadata, total_q = _make_batch(
            device,
            seq_lens=[256],
            extend_lens=[2],
            req_ids=[1],
            include_cpu_mirror=False,
        )

        class _FakePool:
            index_page_size = 64

            def get_index_k_scale_buffer(
                self, layer_id, seq_len_t, page_table, max_len, _l
            ):
                return (
                    torch.zeros(
                        (max_len, 128), dtype=torch.float8_e4m3fn, device=device
                    ),
                    torch.ones((max_len, 1), dtype=torch.float32, device=device),
                )

        build_calls = 0
        orig_build = kpool_idx_mod.build_pooled_page_table_64

        def _counting_build(*args, **kwargs):
            nonlocal build_calls
            build_calls += 1
            return orig_build(*args, **kwargs)

        seen_req_ids = []

        class _FakeIndexer:
            index_kpool = 4
            index_topk = 16
            head_dim = 128
            alt_stream = None

            def _kpool_topk_by_row_chunks(self, **kw):
                return torch.zeros(
                    (kw["q_fp8"].shape[0], 19), dtype=torch.int32, device=device
                )

        indexer = _FakeIndexer()
        q_fp8 = torch.zeros((total_q, 8, 128), dtype=torch.float8_e4m3fn, device=device)
        weights = torch.zeros((total_q, 8), dtype=torch.float32, device=device)

        extra_patches = []
        if device.type == "cpu":
            extra_patches.append(
                patch.object(
                    kpool_mod,
                    "_mqa_logits_row_chunks",
                    side_effect=lambda *, num_rows, **_: (slice(0, num_rows),),
                )
            )

        with (
            patch.object(kpool_mod, "get_token_to_kv_pool", return_value=_FakePool()),
            patch.object(kpool_mod, "get_is_capture_mode", return_value=True),
            patch.object(kpool_mod, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(kpool_mod, "_should_fuse_kpool_topk", return_value=False),
            patch.object(kpool_idx_mod, "build_pooled_page_table_64", _counting_build),
        ):
            for p in extra_patches:
                p.__enter__()
            try:
                fn = _eager_get_topk_ragged()
                fn(indexer, batch, 0, q_fp8, weights, metadata)
                batch.req_pool_indices.fill_(9)
                seen_req_ids.append(batch.req_pool_indices.tolist()[0])
                fn(indexer, batch, 1, q_fp8, weights, metadata)
            finally:
                for p in reversed(extra_patches):
                    p.__exit__(None, None, None)

        self.assertEqual(build_calls, 2)
        self.assertFalse(hasattr(batch, "_kpool_ragged_memo"))
        self.assertFalse(hasattr(batch, "_kpool_req_pool_indices_cpu"))
        self.assertEqual(seen_req_ids, [9])


if __name__ == "__main__":
    unittest.main()
