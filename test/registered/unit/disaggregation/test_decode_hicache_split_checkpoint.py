"""A PD decode restores a recurrent checkpoint whose KV a split left in two tiers.

Splitting a leaf leaves its checkpoint on the tail. With write_back the head
then stays on the device, with no checkpoint and no host copy, once the tail is
evicted to the host. The match ends at the tail's checkpoint, so the prefix the
decode promises the prefill has to end there too.
"""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    HiCacheRestoreResult,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_device_value,
    node_host_value,
)
from sglang.test.kits.unified_radix_cache.hicache import (
    UnifiedRadixCacheHiCacheFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

FULL, MAMBA = ComponentType.FULL, ComponentType.MAMBA
HEAD, PROMPT = 8, 16


class _Queue(DecodeHiCachePreallocMixin, DecodeHiCacheTransferMixin):
    """The decode's own match and restore, over the real cache."""

    _match_prefix_and_lock = DecodePreallocQueue._match_prefix_and_lock

    def __init__(self, cache):
        self.tree_cache = cache
        self.scheduler = SimpleNamespace(enable_decode_hicache=True)
        self.preallocator = SimpleNamespace(prefix_limit=lambda req: None)
        self._take_whole_promised_prefix()


@unittest.skipUnless(torch.cuda.is_available(), "mamba pool fixtures need a GPU")
class TestDecodeHiCacheSplitCheckpoint(
    UnifiedRadixCacheHiCacheFixtures, CustomTestCase
):
    cfg = CacheConfig(components=(FULL, MAMBA), kv_size=64)

    def _split_leaf(self, write_policy):
        """A cached prompt, split at HEAD, with its tail only on the host."""
        self.cache, self.allocator, self.pool = build_fixture(self.cfg)
        self._init_hicache(self.cache, write_policy=write_policy)
        self.prompt = self._make_seq(1, PROMPT)
        self._insert(self.cache, self.allocator, self.pool, self.prompt)
        tail = match_prefix(self.cache, self.prompt).best_match_node
        if write_policy == "write_through":
            self._backup_node(self.cache, tail)
        # Another prompt shares the head, so the match splits the leaf there.
        match_prefix(self.cache, self.prompt[:HEAD] + self._make_seq(1000, 4))
        head = self.cache.tree_core.collect_path_info([tail])[0][0].node_id
        self.assertNotEqual(head, tail)
        self.cache.evict(EvictParams(num_tokens=PROMPT - HEAD))
        self.cache.writing_check(write_back=True)
        self.assertIsNone(node_device_value(self.cache, tail, FULL))
        self.assertIsNotNone(node_host_value(self.cache, tail, MAMBA))
        self.assertIsNotNone(node_device_value(self.cache, head, FULL))
        self.assertIsNone(node_device_value(self.cache, head, MAMBA))
        self.queue = _Queue(self.cache)
        return head, tail

    def _admit(self):
        req = self._make_req(self.pool)
        req.origin_input_ids = array("q", self.prompt + self._make_seq(2000, 4))
        return DecodeRequest(
            req=req,
            kv_receiver=SimpleNamespace(poll=lambda: KVPoll.Success),
            prefix_match=self.queue._match_prefix_and_lock(req),
        )

    def _restore(self, dr):
        self.queue._process_hicache_local_restores([dr])
        for ack in list(self.cache.cache_controller.ack_load_queue):
            ack.finish_event.synchronize()
        self.cache.loading_check()
        self.queue._process_hicache_local_restores([dr])

    def test_the_promise_ends_at_the_checkpoint(self):
        for write_policy in ("write_back", "write_through"):
            with self.subTest(write_policy=write_policy):
                _, tail = self._split_leaf(write_policy)
                dr = self._admit()
                self.assertEqual(dr.prefix_match.decode_prefix_len, PROMPT)

                self._restore(dr)
                self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
                self.queue._commit_hicache_local_restore_to_req(dr)
                self.assertEqual(dr.req.prefix_len, PROMPT)
                self.assertEqual(dr.req.last_node, tail)
                torch.testing.assert_close(
                    self.pool.req_to_token[dr.req.kv.req_pool_idx, :PROMPT].long(),
                    self.cache.path_device_indices(tail).long(),
                )
                self.cache.unlock(dr.req.lock)
                self.cache.sanity_check()

    def test_eviction_cannot_take_a_promised_page_without_a_host_copy(self):
        """The head is on the device alone. Admission evicts for other requests
        before the restore, and nothing could bring the head back."""
        head, _ = self._split_leaf("write_back")
        dr = self._admit()

        self.cache.evict(EvictParams(num_tokens=self.cfg.kv_size))
        self.cache.writing_check(write_back=True)
        self.assertIsNotNone(node_device_value(self.cache, head, FULL))

        self._restore(dr)
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
        self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(dr.req.prefix_len, PROMPT)
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_a_request_that_finds_no_room_leaves_the_tree_unlocked(self):
        """Its device anchor is the root, and it locked the head all the same."""
        head, _ = self._split_leaf("write_back")
        dr = self._admit()
        self.assertEqual(dr.prefix_match.l1_prefix_len, 0)

        self.cache.unlock(dr.req.lock)
        self.cache.evict(EvictParams(num_tokens=self.cfg.kv_size))
        self.cache.writing_check(write_back=True)
        self.assertIsNone(node_device_value(self.cache, head, FULL))
        self.cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
