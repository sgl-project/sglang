"""Unit tests for SGLANG_RADIX_FORCE_MISS.

The flag is gated at the scheduler boundary, so we test the helper directly
plus an end-to-end check of `match_kv_cache` driving a populated
RadixCache.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    MatchResult,
)
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey


class _StubReq:
    def __init__(self, token_ids):
        self.origin_input_ids = array("q", token_ids)
        self.output_ids = array("q")
        self.extra_key = None
        self.cache_salt = None
        self.media_prefix_identity = None
        self._user_cache_salt = None
        self.prefix_len = 0
        self.last_node = None
        self.last_host_node = None
        self.best_match_node = None
        self.host_hit_length = None
        self.num_matched_prefix_tokens = 0
        self.swa_branching_seqlen = None
        self.bidir_prefix_len = -1
        self.skip_radix_cache_insert = False
        self.kv = SimpleNamespace(cache_protected_len=None)

    def _compute_max_prefix_len(self, input_len):
        return max(input_len - 1, 0)


class TestMatchKvCacheForceMiss(unittest.TestCase):
    def test_swa_branching_seqlen_is_cleared_without_new_branch(self):
        class _StubTreeCache:
            def window_reprefill_tail_tokens(self, req=None):
                return 0

            def match_prefix(self, params):
                return MatchResult(
                    device_prefix_len=0,
                    last_device_node=None,
                    last_host_node=None,
                    best_match_node=None,
                    host_hit_length=0,
                    swa_branching_seqlen=None,
                )

        req = _StubReq([1, 2, 3, 4])
        req.swa_branching_seqlen = 8

        match_kv_cache(req, _StubTreeCache())

        self.assertIsNone(req.swa_branching_seqlen)

    def test_force_miss_zeros_req_prefix(self):
        tree = RadixCache.create_simulated()
        tree.insert(
            InsertParams(
                key=RadixKey(token_ids=array("q", [10, 11, 12, 13, 14, 15, 16, 17]))
            )
        )

        # Sanity: without the flag, the same lookup hits.
        baseline_req = _StubReq([10, 11, 12, 13, 99, 100])
        with envs.SGLANG_RADIX_FORCE_MISS.override(False):
            match_kv_cache(baseline_req, tree)
        self.assertGreater(baseline_req.prefix_len, 0)
        self.assertIsNot(baseline_req.last_node, tree.root_node)

        # With the flag, the same lookup is forced to miss.
        forced_req = _StubReq([10, 11, 12, 13, 99, 100])
        with envs.SGLANG_RADIX_FORCE_MISS.override(True):
            match_kv_cache(forced_req, tree)
        self.assertEqual(forced_req.prefix_len, 0)
        self.assertIs(forced_req.last_node, tree.root_node)
        self.assertIs(forced_req.last_host_node, tree.root_node)
        self.assertEqual(forced_req.host_hit_length, 0)

    def test_bidir_checkpoint_and_split_or_staged_matches(self):
        import torch

        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline

        tree = RadixCache.create_simulated()
        tree.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(16, dtype=torch.int64).unsqueeze(0),
            write=lambda _idx, _val: None,
        )
        tree.token_to_kv_pool_allocator = SimpleNamespace(
            free_segment=lambda *_args, **_kwargs: None,
        )
        req = _StubReq(list(range(10, 22)))
        req.full_untruncated_fill_ids = array("q", range(10, 22))
        req.bidir_prefix_len = 4
        req.priority = 0
        req.lock = None
        req.kv = ReqKvInfo(req_pool_idx=0)
        req.kv.set_row_len(12)
        tree.checkpoint(req=req, up_to=12)
        hit = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", range(10, 22))))
        )
        self.assertEqual(hit.device_prefix_len, 4)

        req_zero = _StubReq([1, 2, 3, 4])
        req_zero.full_untruncated_fill_ids = array("q", [1, 2, 3, 4])
        req_zero.bidir_prefix_len = 0
        tree_zero = RadixCache.create_simulated()
        tree_zero.checkpoint(req=req_zero, up_to=4)
        self.assertEqual(tree_zero.total_size(), 0)

        class _SplitTree:
            page_size = 1
            root_node = "root"

            def __init__(self, dev_len, host_len):
                self.dev_len = dev_len
                self.host_len = host_len

            def supports_prefix_sharing(self):
                return True

            def window_reprefill_tail_tokens(self, _req=None):
                return 0

            def root_node_handle(self, extra_key=None):
                return "root"

            def match_prefix(self, _params):
                return MatchResult(
                    device_prefix_len=self.dev_len,
                    last_device_node="dev" if self.dev_len else "root",
                    last_host_node="host" if self.host_len else "root",
                    best_match_node="dev" if self.dev_len else "root",
                    host_hit_length=self.host_len,
                    full_kv_hit_length=0,
                )

        req_split = _StubReq([1, 2, 3, 4, 5, 6])
        req_split.bidir_prefix_len = 4
        req_split.kv = SimpleNamespace(
            cache_protected_len=None,
            holds_mamba=False,
            mamba_cow_src_index=None,
            mamba_needs_clear=False,
        )
        match_kv_cache(req=req_split, tree_cache=_SplitTree(dev_len=2, host_len=2))
        self.assertEqual((req_split.prefix_len, req_split.host_hit_length), (2, 2))

        req_partial = _StubReq([1, 2, 3, 4, 5, 6])
        req_partial.bidir_prefix_len = 4
        req_partial.kv = SimpleNamespace(
            cache_protected_len=None,
            holds_mamba=False,
            mamba_cow_src_index=None,
            mamba_needs_clear=False,
        )
        match_kv_cache(req=req_partial, tree_cache=_SplitTree(dev_len=0, host_len=2))
        self.assertEqual((req_partial.prefix_len, req_partial.host_hit_length), (0, 0))

        resolved = []
        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        handle = object()
        pipeline.staged_prefetches = {
            handle: SimpleNamespace(matched_len=0, num_tokens=2)
        }
        pipeline._resolve_device_covered = lambda r: resolved.append(r)
        staged_req = SimpleNamespace(
            cache_request_handle=handle,
            prefix_len=0,
            bidir_prefix_len=4,
            staged_prefetch_plan="stale",
        )
        self.assertTrue(pipeline.prepare_staged_prefetch(staged_req))
        self.assertEqual(resolved, [staged_req])
        self.assertIsNone(staged_req.staged_prefetch_plan)

    @staticmethod
    def _bidir_tree(insert_state: bool = True) -> RadixCache:
        tree = RadixCache.create_simulated()
        if insert_state:
            state_req = _StubReq(list(range(10, 18)))
            state_req.bidir_prefix_len = 8
            tree.insert(
                InsertParams(
                    key=RadixKey.from_req(state_req, array("q", range(10, 18)))
                )
            )
        return tree

    def test_question_on_cached_state_is_not_inserted(self):
        tree = self._bidir_tree()
        req = _StubReq(list(range(10, 18)) + [99, 100])
        req.bidir_prefix_len = 8

        match_kv_cache(req, tree)

        self.assertTrue(req.skip_radix_cache_insert)

    def test_uncached_question_is_still_inserted(self):
        tree = self._bidir_tree()
        req = _StubReq(list(range(20, 28)) + [99, 100])
        req.bidir_prefix_len = 8

        match_kv_cache(req, tree)

        self.assertFalse(req.skip_radix_cache_insert)

    def test_state_only_request_is_still_inserted(self):
        tree = self._bidir_tree()
        req = _StubReq(list(range(10, 18)))
        req.bidir_prefix_len = 8

        match_kv_cache(req, tree)

        self.assertFalse(req.skip_radix_cache_insert)

    def test_rematch_after_eviction_restores_insert_unless_externally_set(self):
        tree = self._bidir_tree()
        req = _StubReq(list(range(10, 18)) + [99, 100])
        req.bidir_prefix_len = 8

        match_kv_cache(req, tree)
        self.assertTrue(req.skip_radix_cache_insert)

        # Simulate state eviction between probe and admission: matching an empty tree
        # clears the bidir-set flag so this request will cache the state on finish.
        match_kv_cache(req, self._bidir_tree(insert_state=False))
        self.assertFalse(req.skip_radix_cache_insert)

        # An externally set skip_radix_cache_insert must stay True on miss.
        ext_req = _StubReq(list(range(20, 28)) + [99, 100])
        ext_req.bidir_prefix_len = 8
        ext_req.skip_radix_cache_insert = True
        match_kv_cache(ext_req, tree)
        self.assertTrue(ext_req.skip_radix_cache_insert)


if __name__ == "__main__":
    unittest.main()
