import unittest
from types import SimpleNamespace

import torch

from sglang.srt.beam_search.batch_tail import extra_beam_decode_tokens
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.fork import (
    clone_paged_prompt_tail,
    collect_orphan_slots,
    free_member_rows,
    remap_paged_kv,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Cache(QSATokenToKVPool):
    def __init__(self):
        self.requests = SimpleNamespace(
            req_to_token=torch.zeros((4, 192), dtype=torch.int32)
        )
        self.values = torch.arange(8 * 64, dtype=torch.int64)
        self.qsa_compress_ratio = 4
        self.qsa_compressed_capacity = 8 * 64 // self.qsa_compress_ratio
        self.qsa_compressed_flat = torch.arange(2 * self.qsa_compressed_capacity).view(
            2, self.qsa_compressed_capacity
        )
        self.qsa_compressed_k_buffer_pool = list(self.qsa_compressed_flat.unbind(0))
        self.qsa_key_state_buffer_pool = [torch.arange(16).reshape(16, 1)]
        self.qsa_rope_position_buffer = torch.arange(48).reshape(16, 3)
        self.pages_freed = []
        self.rows_freed = []

    def move_kv_cache(self, tgt_loc, src_loc):
        self.values[tgt_loc] = self.values[src_loc]

    def free_tokens(self, slots):
        self.pages_freed.extend((slots // 64).tolist())

    def release_rows(self, rows):
        self.rows_freed.extend(rows)


class _KV:
    req_pool_idx = 1
    kv_allocated_len = 70

    def set_row_len(self, length):
        self.kv_allocated_len = length


class _Request:
    def __init__(self, group):
        self.kv = _KV()
        self.beam_group = group


class TestPagedBeamFork(CustomTestCase):
    def setUp(self):
        self.group = BeamGroup(beam_width=3, max_new_tokens=65, page_size=64)
        self.leader = _Request(self.group)
        self.group.leader = self.leader
        self.group.prompt_len = 70
        self.group.all_rows = torch.tensor([1, 2, 3])
        self.group.member_rows = self.group.all_rows[1:]
        self.group.member_rows_cpu = self.group.member_rows

    def test_partial_pages_are_private_complete_pages_alias_and_prompt_is_restored(
        self,
    ):
        group = self.group
        cache = _Cache()
        table = cache.requests.req_to_token
        table[1:, :70] = torch.arange(64, 134, dtype=torch.int32)
        clone_paged_prompt_tail(
            group=group,
            req_to_token=table,
            pool=cache,
            new_slots=torch.arange(192, 384),
        )
        self.assertEqual(table[1:, 64].tolist(), [192, 256, 320])
        original_suffix = cache.values[128:134].expand(3, -1)
        torch.testing.assert_close(
            cache.values[table[1:, 64:70].long()], original_suffix
        )
        compressed = cache.qsa_compressed_flat
        torch.testing.assert_close(
            compressed[:, table[1:, 64] // 4], compressed[:, 32:33].expand(2, 3)
        )

        table[1:, 70:128] = table[1:, 64, None] + torch.arange(6, 64)
        compressed[:, table[1:, 68] // 4] = torch.arange(6).view(2, 3)
        expected = cache.values[table[1:, 64:75].long()][[2, 2, 0]]
        expected_compressed = compressed[:, (table[1:, 68] // 4)[[2, 2, 0]]]
        old, new = remap_paged_kv(
            group=group,
            req_to_token=table,
            pool=cache,
            parents=torch.tensor([2, 2, 0]),
            seq_len=75,
        )
        torch.testing.assert_close(cache.values[table[1:, 64:75].long()], expected)
        torch.testing.assert_close(
            compressed[:, table[1:, 68] // 4], expected_compressed
        )
        self.assertEqual(table[1:, 74].unique().numel(), 3)
        self.assertEqual(collect_orphan_slots(old, new).numel(), 0)

        table[1:, 75:128] = table[1:, 64, None] + torch.arange(11, 64)
        old, new = remap_paged_kv(
            group=group,
            req_to_token=table,
            pool=cache,
            parents=torch.tensor([0, 0, 2]),
            seq_len=128,
        )
        self.assertEqual(table[1, 64].item(), table[2, 64].item())
        cache.free_tokens(collect_orphan_slots(old, new))
        self.leader.kv.kv_allocated_len = 128
        free_member_rows(group, cache)
        torch.testing.assert_close(
            table[1, :70], torch.arange(64, 134, dtype=torch.int32)
        )
        self.assertCountEqual(cache.pages_freed, [3, 4, 5])
        self.assertEqual(cache.rows_freed, [2, 3])
        self.assertEqual(self.leader.kv.kv_allocated_len, 70)

    def test_budget_charges_prompt_tail_clone_and_new_pages_once(self):
        reqs = [self.leader]
        self.assertEqual(self.group.decode_slot_budget(), 6 * 64)
        self.assertEqual(extra_beam_decode_tokens(reqs, page_size=64), 3 * 64)

        self.leader.kv.kv_allocated_len = 71
        self.assertEqual(self.group.decode_slot_budget(), 3 * 64)
        self.assertEqual(extra_beam_decode_tokens(reqs, page_size=64), 0)

        self.leader.kv.kv_allocated_len = 128
        self.assertEqual(extra_beam_decode_tokens(reqs, page_size=64), 2 * 64)

    def test_pending_index_keys_and_positions_follow_parent_before_compression(self):
        cache = _Cache()
        buffers = (*cache.qsa_key_state_buffer_pool, cache.qsa_rope_position_buffer)
        originals = [buffer.view(4, 4, -1).clone() for buffer in buffers]
        cache.fork_beam_indexer_rows(
            src=torch.tensor([3, 3, 1]), dst=torch.tensor([1, 2, 3]), seq_len=71
        )
        for after, before in zip(buffers, originals, strict=True):
            actual = after.view_as(before)
            torch.testing.assert_close(actual[1:, :3], before[[3, 3, 1], :3])
            torch.testing.assert_close(actual[:, 3], before[:, 3])


if __name__ == "__main__":
    unittest.main()
