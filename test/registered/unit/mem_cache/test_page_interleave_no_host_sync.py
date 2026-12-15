# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU host-sync checks for page-interleaved KV extend and writes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_page_interleave_shard import (
    GS,
    PS,
    N,
    _chain_pages,
    _chain_row,
    _make_spec,
    _reference_prefix_slots,
    _sync_debug_error,
)

from sglang.srt.environ import envs
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveMLATokenToKVPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestPageInterleaveNoHostSync(CustomTestCase):
    def _pool(self, rank):
        # Simulate one shard at a time. No distributed group or KV transfer.
        group = SimpleNamespace(
            world_size=N, rank_in_group=rank, cpu_group=None, device="cuda"
        )
        with (
            envs.SGLANG_ENABLE_KV_SHARD_ZERO_SM_GATHER.override(False),
            envs.SGLANG_DEBUG_MEMORY_POOL.override(False),
            patch("sglang.srt.mem_cache.page_interleave_pool.PyNcclCommunicator"),
        ):
            return PageInterleaveMLATokenToKVPool(
                size=16 * PS,
                page_size=PS,
                dtype=torch.bfloat16,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
                layer_num=1,
                device="cuda",
                enable_memory_saver=False,
                shard_spec=_make_spec(rank),
                shard_group=group,
            )

    def test_plan_without_host_sync(self):
        """Shared prefixes must not require a device-to-host unique count."""
        # Rank 3 has nothing to send. Request order differs from the page table.
        shared = _chain_pages(base=0, n_pages=2)
        prefixes = [shared, [], shared]
        chunks = [10 * N + 2, 11 * N, 12 * N + 2]
        table = torch.zeros((4, 3 * PS), dtype=torch.int32)
        ids = [2, 0, 3]
        lengths = []
        for row, prefix, chunk in zip(ids, prefixes, chunks):
            length = len(prefix) * PS + 1
            table[row, :length] = _chain_row(prefix + [chunk], length)
            lengths.append(length)
        table = table.cuda()
        indices = torch.tensor(ids, device="cuda")
        prefix_lens = [len(p) * PS for p in prefixes]
        seq_lens = torch.tensor(lengths, device="cpu")
        slots, block = _reference_prefix_slots(prefixes)
        for rank in range(N):
            pool = self._pool(rank)
            with patch.object(pool, "_prefetch_layer"), _sync_debug_error("cuda"):
                pool.begin_shard_extend(table, indices, prefix_lens, seq_lens)

            expected = torch.full_like(pool._page_pos, pool._trash_base // PS)
            for page, slot in slots.items():
                expected[page] = slot
            for i, page in enumerate(chunks):
                expected[page] = pool._chunk_base // PS + i
            self.assertTrue(torch.equal(pool._page_pos, expected))
            owned = [p // N for p in shared if p % N == rank]
            self.assertEqual(
                pool._send_pages.tolist(), owned + [0] * (block - len(owned))
            )

    def test_write_plan_without_host_sync(self):
        """Filtering nonlocal writes must not read back the owned row count."""
        pool = self._pool(N - 1)
        pool._shard_extend_active = True
        loc = torch.arange(5 * GS, 6 * GS, device="cuda")
        with _sync_debug_error("cuda"):
            rows = pool._get_write_plan(loc)

        expected = torch.zeros_like(loc)
        expected[-PS:] = torch.arange(5 * PS, 6 * PS, device="cuda")
        self.assertTrue(torch.equal(rows, expected))

    def test_single_request_extend_without_host_sync(self):
        """A single CUDA request index must not be read as a host scalar."""
        n = PS - 1
        loc = torch.arange(GS, GS + n, device="cuda")
        table = torch.zeros((2, PS), dtype=torch.int32, device="cuda")
        table[1, :n] = loc
        indices = torch.tensor([1], device="cuda")
        layer = SimpleNamespace(layer_id=0)
        # No prefix, so the real write can run without any collective.
        for rank in (0, 1):
            with self.subTest(rank=rank):
                pool = self._pool(rank)
                cache_k = torch.arange(
                    n * pool.kv_cache_dim, dtype=pool.dtype, device="cuda"
                ).view(n, 1, -1)
                with _sync_debug_error("cuda"):
                    pool.begin_shard_extend(table, indices, [0], [n])
                    pool.set_kv_buffer(layer, loc, cache_k, None)

                # Both ranks stage the chunk. Only rank 0 persists it;
                # rank 1 must not even write the reserved padding row.
                start = pool.shard_spec.max_prefix_tokens
                scratch = pool.get_key_buffer(0)
                self.assertTrue(torch.equal(scratch[start : start + n], cache_k))
                expected = torch.zeros_like(pool.kv_buffer[0])
                if rank == 0:
                    expected[PS : PS + n] = cache_k
                self.assertTrue(torch.equal(pool.kv_buffer[0], expected))


if __name__ == "__main__":
    unittest.main()
