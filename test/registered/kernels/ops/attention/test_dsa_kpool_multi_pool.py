"""CUDA regressions for DSA kpool cache writes."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa import dsa_indexer_kpool as indexer_module
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    INDEX_HEAD_DIM,
    kpool_assemble_softmax_rotate_write_cache,
    kpool_max_closed_pools,
    kpool_write_tail_and_maybe_compress,
    update_kpool_write_plan_cuda_graph,
)
from sglang.srt.layers.attention.dsa.kpool_plan import (
    _alloc_kpool_write_plan_buffers,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "Test requires CUDA")
class TestDsaKpoolMultiPool(CustomTestCase):
    POOL_SIZE = 4
    PAGE_SIZE = 256
    INDEX_PAGE_SIZE = 64
    NUM_DRAFT_TOKENS = 6

    def _pool(self) -> SimpleNamespace:
        return SimpleNamespace(
            page_size=self.PAGE_SIZE,
            index_head_dim=INDEX_HEAD_DIM,
            index_page_size=self.INDEX_PAGE_SIZE,
            index_kpool=self.POOL_SIZE,
            tail_extra_slots=self.NUM_DRAFT_TOKENS,
            quant_block_size=128,
        )

    def _empty_cache(self) -> torch.Tensor:
        page_nbytes = self.INDEX_PAGE_SIZE * INDEX_HEAD_DIM + self.INDEX_PAGE_SIZE * 4
        return torch.zeros((1, page_nbytes), dtype=torch.uint8, device="cuda")

    def test_write_plan_records_every_candidate_pool(self):
        batch_size = 2
        num_draft_tokens = self.NUM_DRAFT_TOKENS
        max_closed_pools = kpool_max_closed_pools(num_draft_tokens, self.POOL_SIZE)
        self.assertEqual(max_closed_pools, 2)

        plan = _alloc_kpool_write_plan_buffers(
            max_bs=batch_size,
            num_draft_tokens=num_draft_tokens,
            kpool=self.POOL_SIZE,
            device=torch.device("cuda"),
            is_verify=True,
        )
        self.assertEqual(plan.write_loc.shape, (batch_size, max_closed_pools))

        write_start = torch.tensor([3, 255], dtype=torch.int32, device="cuda")
        req_pool_indices = torch.tensor([7, 11], dtype=torch.int64, device="cuda")
        real_page_table = torch.zeros(
            (batch_size * num_draft_tokens, 8),
            dtype=torch.int32,
            device="cuda",
        )
        real_page_table[:num_draft_tokens, 0] = 2 * self.POOL_SIZE
        real_page_table[:num_draft_tokens, 4] = 3 * self.POOL_SIZE
        real_page_table[num_draft_tokens:, 0] = 5 * self.POOL_SIZE
        real_page_table[num_draft_tokens:, 4] = 6 * self.POOL_SIZE

        update_kpool_write_plan_cuda_graph(
            write_start=write_start,
            req_pool_indices=req_pool_indices,
            real_page_table=real_page_table,
            req_out=plan.req,
            write_start_out=plan.write_start,
            tail_logical_start_out=plan.tail_logical_start,
            write_loc_out=plan.write_loc,
            pool_seqlens_per_q_out=plan.pool_seqlens_per_q,
            seqlens_per_q_out=plan.seqlens_per_q,
            kpool=self.POOL_SIZE,
            num_draft_tokens=num_draft_tokens,
            index_page_size=self.INDEX_PAGE_SIZE,
        )

        torch.testing.assert_close(plan.req, req_pool_indices)
        torch.testing.assert_close(plan.write_start, write_start)
        torch.testing.assert_close(
            plan.tail_logical_start,
            torch.tensor([0, 252], dtype=torch.int32, device="cuda"),
        )
        torch.testing.assert_close(
            plan.write_loc,
            torch.tensor(
                [
                    [2 * self.INDEX_PAGE_SIZE, 2 * self.INDEX_PAGE_SIZE + 1],
                    [
                        5 * self.INDEX_PAGE_SIZE + 63,
                        6 * self.INDEX_PAGE_SIZE,
                    ],
                ],
                dtype=torch.int64,
                device="cuda",
            ),
        )

    def _run_compress_case(self, effective_n: int, expected_closed_pools: int):
        torch.manual_seed(42)
        pool = self._pool()
        num_draft_tokens = self.NUM_DRAFT_TOKENS
        tail_size = self.POOL_SIZE + num_draft_tokens
        write_start_value = 3

        key = torch.randn(
            num_draft_tokens, INDEX_HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        score = torch.randn_like(key)
        ape = torch.randn(
            self.POOL_SIZE, INDEX_HEAD_DIM, dtype=torch.float32, device="cuda"
        )
        tail_k_initial = torch.randn(
            1, tail_size, INDEX_HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        tail_score_initial = torch.randn_like(tail_k_initial)

        tail_k_expected = tail_k_initial.clone()
        tail_score_expected = tail_score_initial.clone()
        for i in range(num_draft_tokens):
            physical_slot = (write_start_value + i) % tail_size
            tail_k_expected[0, physical_slot] = key[i]
            tail_score_expected[0, physical_slot] = score[i]

        expected_cache = self._empty_cache()
        dummy_chunk = torch.zeros(
            1, INDEX_HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        kpool_assemble_softmax_rotate_write_cache(
            pool=pool,
            buf=expected_cache,
            chunk_k=dummy_chunk,
            chunk_score=dummy_chunk,
            tail_k=tail_k_expected,
            tail_score=tail_score_expected,
            req_pool_idx=torch.zeros(
                expected_closed_pools, dtype=torch.int64, device="cuda"
            ),
            n_from_tail=torch.full(
                (expected_closed_pools,),
                self.POOL_SIZE,
                dtype=torch.int32,
                device="cuda",
            ),
            chunk_src_start=torch.zeros(
                expected_closed_pools, dtype=torch.int64, device="cuda"
            ),
            tail_logical_base=torch.arange(
                0,
                expected_closed_pools * self.POOL_SIZE,
                self.POOL_SIZE,
                dtype=torch.int32,
                device="cuda",
            ),
            ape=ape,
            loc=torch.arange(expected_closed_pools, dtype=torch.int64, device="cuda"),
            round_scale=False,
        )

        actual_cache = self._empty_cache()
        tail_k_actual = tail_k_initial.clone()
        tail_score_actual = tail_score_initial.clone()
        kpool_write_tail_and_maybe_compress(
            pool=pool,
            buf=actual_cache,
            key=key,
            score=score,
            tail_k=tail_k_actual,
            tail_score=tail_score_actual,
            ape=ape,
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device="cuda"),
            write_start=torch.tensor(
                [write_start_value], dtype=torch.int32, device="cuda"
            ),
            tail_logical_start=torch.zeros(1, dtype=torch.int32, device="cuda"),
            write_loc=torch.tensor([[0, 1]], dtype=torch.int64, device="cuda"),
            out_cache_loc=torch.arange(
                1, num_draft_tokens + 1, dtype=torch.int64, device="cuda"
            ),
            num_draft_tokens=num_draft_tokens,
            round_scale=False,
            effective_n_per_batch=torch.tensor(
                [effective_n], dtype=torch.int32, device="cuda"
            ),
        )

        torch.testing.assert_close(tail_k_actual, tail_k_expected, atol=0, rtol=0)
        torch.testing.assert_close(
            tail_score_actual, tail_score_expected, atol=0, rtol=0
        )
        torch.testing.assert_close(actual_cache, expected_cache, atol=0, rtol=0)

    def test_compresses_two_pools_when_draft_window_closes_two(self):
        self._run_compress_case(
            effective_n=self.NUM_DRAFT_TOKENS,
            expected_closed_pools=2,
        )

    def test_effective_n_only_compresses_accepted_pools(self):
        self._run_compress_case(effective_n=2, expected_closed_pools=1)


@unittest.skipUnless(torch.cuda.is_available(), "Test requires CUDA")
class TestDsaKpoolDecodeWritePadding(CustomTestCase):
    POOL_SIZE = 4
    TAIL_EXTRA_SLOTS = 6
    INDEX_PAGE_SIZE = 64
    # Last slot of the second pool, so the write also compresses into the cache.
    REAL_POS = 7

    def _decode_write(self, num_key_rows: int):
        torch.manual_seed(0)
        tail_size = self.POOL_SIZE + self.TAIL_EXTRA_SLOTS
        page_nbytes = self.INDEX_PAGE_SIZE * INDEX_HEAD_DIM + self.INDEX_PAGE_SIZE * 4
        buf = torch.zeros((1, page_nbytes), dtype=torch.uint8, device="cuda")
        tail_k = torch.randn(
            2, tail_size, INDEX_HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        tail_score = torch.randn_like(tail_k)
        pool = SimpleNamespace(
            kpool_use_compress=True,
            start_layer=0,
            page_size=256,
            index_head_dim=INDEX_HEAD_DIM,
            index_page_size=self.INDEX_PAGE_SIZE,
            index_kpool=self.POOL_SIZE,
            tail_extra_slots=self.TAIL_EXTRA_SLOTS,
            get_index_k_with_scale_buffer=lambda layer_id: buf,
            _compress_tail_k=[tail_k],
            _compress_tail_score=[tail_score],
        )
        pool.kpool_decode_update_index_cache = MethodType(
            DSATokenToKVPool.kpool_decode_update_index_cache, pool
        )
        indexer = SimpleNamespace(
            index_kpool_compress_ape=torch.randn(
                self.POOL_SIZE, INDEX_HEAD_DIM, dtype=torch.float32, device="cuda"
            ),
            scale_fmt=None,
        )
        # Row 0 is request 1; MLP sync pads with request 0, position 0, slot 0.
        key = torch.randn(4, INDEX_HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        gate_score = torch.randn_like(key)
        positions = torch.tensor([self.REAL_POS, 0, 0, 0], device="cuda")
        forward_batch = SimpleNamespace(
            req_pool_indices=torch.tensor([1, 0, 0, 0], device="cuda")[:num_key_rows],
            out_cache_loc=torch.tensor([8, 0, 0, 0], device="cuda")[:num_key_rows],
        )
        metadata = SimpleNamespace(
            get_seqlens_int32=lambda: torch.tensor(
                [self.REAL_POS + 1], dtype=torch.int32, device="cuda"
            ),
            get_page_table_64=lambda: torch.zeros(
                (1, 4), dtype=torch.int32, device="cuda"
            ),
        )
        with patch.object(indexer_module, "get_token_to_kv_pool", return_value=pool):
            IndexerKPool._compress_write_decode(
                indexer,
                key=key[:num_key_rows],
                gate_score=gate_score[:num_key_rows],
                positions=positions[:num_key_rows],
                forward_batch=forward_batch,
                layer_id=0,
                metadata=metadata,
            )
        return (buf, tail_k, tail_score), key[0]

    def test_decode_write_ignores_mlp_sync_padded_key_rows(self):
        """Eager decode under attention DP pads key past the rows its metadata
        covers; the write must accept the padded rows and match the unpadded write."""
        padded, _ = self._decode_write(num_key_rows=4)
        unpadded, real_key = self._decode_write(num_key_rows=1)
        for actual, expected in zip(padded, unpadded):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        buf, tail_k, _ = unpadded
        tail_slot = self.REAL_POS % (self.POOL_SIZE + self.TAIL_EXTRA_SLOTS)
        self.assertTrue(torch.equal(tail_k[1, tail_slot], real_key))
        self.assertTrue(bool(buf.any()))


if __name__ == "__main__":
    unittest.main()
