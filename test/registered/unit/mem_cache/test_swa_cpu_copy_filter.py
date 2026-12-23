import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from test_unified_byte_budget_sizing import _swa_factory

from sglang.srt.mem_cache.swa_memory_pool import filter_window_cpu_copy
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROWS = 4


def _window(chunk_size: int = ROWS) -> SimpleNamespace:
    return SimpleNamespace(cpu_offloading_chunk_size=chunk_size)


def _rows(t: int):
    return torch.arange(ROWS * 2).reshape(ROWS, 2) + t * 100


def _chunk(num_tensors: int):
    """swa_kv_cpu is layers -> chunks -> tensors; one layer, one chunk here."""
    return [[[_rows(t) for t in range(num_tensors)]]]


class TestSWACpuCopyFilter(unittest.TestCase):
    def test_keeps_every_tensor_a_chunk_carries(self):
        """A quantized sub-pool puts the block scales in the same chunk as K/V.
        Trimming rows must not drop them: the load side unpacks whatever the get
        side produced, and a short chunk resumes against the wrong exponents."""
        row_mask = torch.tensor([True, False, True, False])

        filtered = filter_window_cpu_copy(
            _window(), swa_kv_cpu=_chunk(4), row_mask=row_mask
        )

        self.assertEqual(len(filtered[0][0]), 4)
        for t, tensor in enumerate(filtered[0][0]):
            expected = _rows(t)[row_mask]
            self.assertTrue(torch.equal(tensor, expected))

    def test_filters_bare_tensor_mla_chunks(self):
        """MLA window sub-pools return a bare tensor per chunk rather than a
        [k, v, ...] list; filtering must preserve chunk shape and rechunking."""
        chunk0 = torch.arange(4 * 1 * 6).reshape(4, 1, 6)
        chunk1 = torch.arange(4 * 1 * 6, 7 * 1 * 6).reshape(3, 1, 6)
        row_mask = torch.tensor([True, False, True, True, False, True, False])

        filtered = filter_window_cpu_copy(
            _window(chunk_size=3), swa_kv_cpu=[[chunk0, chunk1], []], row_mask=row_mask
        )

        self.assertEqual(len(filtered), 2)
        self.assertEqual(filtered[1], [])
        self.assertEqual([c.shape for c in filtered[0]], [(3, 1, 6), (1, 1, 6)])
        expected = torch.cat([chunk0, chunk1], dim=0)[row_mask]
        self.assertTrue(torch.equal(torch.cat(filtered[0], dim=0), expected))


class TestUnifiedSWATransfers(CustomTestCase):
    def test_offload_names_live_window_pages_by_owner_ids(self):
        # The copy translates them when it is submitted, after any page move.
        from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
            DecodeKVCacheOffloadManager,
        )

        for tombstone_tokens in (0, 4, 12):
            with self.subTest(tombstone_tokens=tombstone_tokens):
                bundle = _swa_factory(page_size=4)
                allocator = bundle.token_to_kv_pool_allocator
                indices = allocator.alloc(12)
                allocator.free_swa(indices[:tombstone_tokens])
                raw = bundle.arena.raw
                raw.copy_(torch.arange(raw.numel()).remainder(251).to(torch.uint8))
                manager = object.__new__(DecodeKVCacheOffloadManager)
                manager.token_to_kv_pool_allocator = allocator
                manager.kv_cache = bundle.token_to_kv_pool
                manager._unified_window = True
                full, transfers = manager._resolve_offload_transfers(indices)
                self.assertTrue(torch.equal(full, indices))
                if tombstone_tokens == len(indices):
                    self.assertEqual(transfers, [])
                    continue
                self.assertTrue(
                    torch.equal(transfers[0].device_indices, indices[tombstone_tokens:])
                )
                expected_pages = allocator.swa_v2p_page_table[
                    indices[tombstone_tokens::4] // 4
                ]
                rows = allocator.storage.window_ids(
                    allocator.swa_attn_allocator.sub_pool_name,
                    transfers[0].device_indices,
                )
                pages = rows[::4] // 4
                buffer = manager.kv_cache.layer_router.view(
                    "swa"
                ).get_page_envelope_buffer()
                self.assertTrue(
                    torch.equal(buffer[pages].clone(), buffer[expected_pages])
                )
                self.assertTrue(torch.equal(pages, expected_pages))

    def test_cpu_copy_round_trip_with_request_index_and_swa_tombstone(self):
        bundle = _swa_factory(page_size=4)
        allocator = bundle.token_to_kv_pool_allocator
        pool = bundle.token_to_kv_pool
        indices = allocator.alloc(12)
        allocator.free_swa(indices[:4])
        raw = bundle.arena.raw
        raw.copy_(torch.arange(raw.numel()).remainder(251).to(torch.uint8))
        full_pages = allocator.translate_kv_indices_for_transfer(indices)[::4] // 4
        swa_pages = allocator.translate_swa_indices_for_transfer(indices[4:])[::4] // 4
        full_buffer, swa_buffer = (
            raw[: side.num_pages * side.entry_bytes_per_page].view(
                side.num_pages, side.entry_bytes_per_page
            )
            for side in (allocator.full_attn_allocator, allocator.swa_attn_allocator)
        )
        expected_full = full_buffer[full_pages].clone()
        expected_swa = swa_buffer[swa_pages].clone()

        # The buffers are CPU tensors; no device synchronization is needed.
        with mock.patch(
            "sglang.srt.mem_cache.memory_pool.current_platform.synchronize"
        ):
            saved = allocator.get_cpu_copy(indices, req_pool_index=0)
            raw.zero_()
            allocator.load_cpu_copy(saved, indices, req_pool_index=0)

        self.assertTrue(torch.equal(full_buffer[full_pages], expected_full))
        self.assertTrue(torch.equal(swa_buffer[swa_pages], expected_swa))
        # Only the window rows still mapped are saved: the tombstoned four are not.
        window = saved.bands[allocator.swa_attn_allocator.sub_pool_name]
        self.assertEqual(window.positions.tolist(), list(range(4, 12)))


if __name__ == "__main__":
    unittest.main()
