"""Weighted pooling and three-axis RoPE anchors across chunk boundaries."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.ling.csa_metadata import _extend_write_plan
from sglang.srt.layers.attention.ling.csa_ops import (
    gather_csa_index_keys,
    store_csa_index_keys,
    update_extend_pending,
)
from sglang.srt.layers.attention.ling.csa_pending import LingCSAPendingCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLingCSAMath(CustomTestCase):
    def test_pending_transfer_and_slot_reuse(self):
        config = SimpleNamespace(
            compress_ratio=4, index_head_dim=128, weighted_pooling=True, position_axes=3
        )
        pool = ReqToTokenPool(2, 128, "cpu", False)
        cache = LingCSAPendingCache(config, [15, 7], pool, "cpu")
        ptrs, sizes, strides, layers = cache.qsa_pending_state_entries()
        rows = [buf for _, buf in cache.pending_rows()]
        self.assertEqual(layers, [7] * 5 + [15] * 5)
        self.assertEqual(ptrs, [buf.data_ptr() for buf in rows])
        self.assertEqual(strides, [1024, 1024, 24, 8, 8] * 2)
        self.assertEqual(sizes, [3 * stride for stride in strides])
        self.assertEqual(cache.nbytes, sum(sizes) + 3 * 8 * 3)
        empty = LingCSAPendingCache(
            config, [], ReqToTokenPool(1, 128, "cpu", False), "cpu"
        )
        self.assertEqual(empty.qsa_pending_state_entries(), ([], [], [], []))

        src, dst = pool.alloc_rows(2)
        for i, buf in enumerate(rows, 1):
            buf[src].fill_(i)
        cache.on_disagg_decode_commit(slot=src, seq_len=68, is_fake_transfer=False)
        for tail in cache.pending.values():
            self.assertEqual(tail.generation[src].item(), 1)
        saved = cache.cpu_copy(src)
        pool.free_rows([src])
        pool.alloc_rows(1)
        cache.on_disagg_decode_commit(slot=src, seq_len=67, is_fake_transfer=True)
        pool.free_rows([dst])
        pool.alloc_rows(1)
        cache.load_cpu_copy(saved, dst)
        for i, buf in enumerate(rows, 1):
            self.assertTrue((buf[dst] == i).all())
        for tail in cache.pending.values():
            self.assertEqual(tail.generation[src].item(), 2)
            self.assertEqual(tail.generation[dst].item(), 2)
            self.assertEqual(tail.raw_key[src].count_nonzero().item(), 0)
            self.assertEqual(tail.raw_gate[src].count_nonzero().item(), 0)
            self.assertEqual(tail.block_start_position[src].tolist(), [64] * 3)
            self.assertEqual(tail.valid_count[src].item(), 3)
            self.assertEqual(tail.expected_prefix[src].item(), 67)

    def test_noncontiguous_index_pages(self):
        buffer = torch.zeros(3, 2112, dtype=torch.uint8)
        keys = torch.arange(18).view(-1, 1).expand(-1, 128).to(torch.float8_e4m3fn)
        scales = torch.arange(1, 19).float()
        slots = torch.cat((torch.arange(32, 48), torch.tensor([16, 17])))
        store_csa_index_keys(buffer, slots, keys, scales, slots != 17)
        k, s = gather_csa_index_keys(buffer, 18, torch.tensor([2, 1]))
        torch.testing.assert_close(k[:17].float(), keys[:17].float())
        torch.testing.assert_close(s[:17], scales[:17])
        self.assertEqual(s[17].item(), 0)

    def test_weighted_chunks_preserve_three_axis_anchors(self):
        rng = torch.Generator().manual_seed(42)
        keys, gates = torch.randn(2, 10, 8, generator=rng).bfloat16()
        bias = torch.randn(4, 8, generator=rng)
        pos = torch.arange(30).view(3, 10)
        table = torch.arange(20).view(2, 10)

        def pool(lengths):
            config = SimpleNamespace(
                compress_ratio=4,
                index_head_dim=8,
                position_axes=3,
                weighted_pooling=True,
            )
            pool = ReqToTokenPool(1, 10, "cpu", False)
            pending = LingCSAPendingCache(config, [7], pool, "cpu").pending[7]
            start, blocks, anchors = 0, [], []
            for length in lengths:
                rows = slice(start, start + length)
                plan = _extend_write_plan(1, [start], [length], [True], 4, "cpu")
                meta = SimpleNamespace(
                    request_slots=torch.tensor([1]),
                    request_generations=torch.tensor([7]),
                    active_request_mask=torch.tensor([True]),
                    prefix_lens=torch.tensor([start]),
                    extend_lens=torch.tensor([length]),
                    write_plan=plan,
                )
                result = update_extend_pending(
                    keys[rows], gates[rows], bias, pos[:, rows], meta, pending, table, 4
                )
                blocks.append(result.raw_key)
                anchors.append(result.rope_positions)
                start += length
            torch.testing.assert_close(torch.cat(anchors, dim=1), pos[:, [0, 4]])
            torch.testing.assert_close(pending.block_start_position[1], pos[:, 8])
            return torch.cat(blocks)

        torch.testing.assert_close(pool([3, 2, 5]), pool([10]))


if __name__ == "__main__":
    unittest.main()
